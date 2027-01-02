# Changelog

All notable changes to `rlm-harness`. Format loosely follows
[Keep a Changelog](https://keepachangelog.com/). Versions track
`rlm_harness/__init__.__version__` and `pyproject.toml` (kept in sync).

## [2.7.0] - 2027-01-03

`run_in_subprocess` can now return a large report or raise an exception with a long message
without hanging. On POSIX, a timeout also stops other processes in the child's process group.

### Fixed

- A large report or exception could fill the pipe and leave the caller waiting for a child
  that had already finished its work. The caller now reads while the child sends. On POSIX,
  `timeout_s` still applies if the transfer stalls. A timeout message distinguishes an incomplete
  transfer from a child that sent its result but failed to exit in time. [#6](https://github.com/qazbnm456/rlm-harness/pull/6)
- A sandbox could keep running after a timeout. On POSIX, the child now starts a new session.
  A timeout signals its process group, and the child watches for its caller to exit so it can
  stop the group if the caller dies. [#5](https://github.com/qazbnm456/rlm-harness/pull/5)
- If the child runs out of memory while serializing its result, the caller can now receive
  `MemoryError` with the reason.
- Failed `LargeText` staging now cleans up partial input even when construction fails before
  the caller can close the object. Concurrent sandbox starts share one patched runner, and a
  failed write discards the incomplete copy.
- `AntigravityLM` removes its generated agent and schema after each call. The CLI's own
  conversation history is unchanged.
- `serve_harness` restores the caller's working directory after isolated runs. A failed run
  leaves its files available for diagnosis and releases its newly created directory if empty.
- `download_model` cleans up redundant partial downloads after verifying the installed file.
  Interrupted downloads can still resume. A failed installation marker write cleans up its
  temporary file.

### Upgrading

- On POSIX, check factories that call `os.setsid()` or `os.setpgrp()`. The child already leads
  its session, so those calls can raise `PermissionError`. The first `SIGTERM` normally raises
  `SystemExit` in the child's main thread, giving cleanup code time to run during `grace_period_s`.
- If the caller ignores `SIGCHLD`, `run_in_subprocess` now raises `RuntimeError` before starting
  a child. Check the host's signal settings if you previously saw unexplained timeouts.
- If you use `subprocess_step_runner` or call `run_in_subprocess` from a worker thread on POSIX,
  set `timeout_s` to bound the wait. A single Ctrl-C at the terminal no longer reaches the child.
- A CLI in a separate session can outlive a timeout when a worker thread is waiting for it,
  including under `llm_query_batched`. On Windows, a timeout still stops only the child, and
  a read already in progress can outlast the deadline. See the
  [subprocess guide](rlm_harness/README.md#run_in_subprocess-a-safe-isolated-subprocess-primitive-isolationpy).

## [2.6.0] - 2026-12-21

The planner and subqueries can now use a local Codex CLI signed in with a personal ChatGPT subscription. Claude sends subqueries that start with a slash to the model as plain text.

### Added

- `codex/<id>` routes either role to `rlm_harness.community.CodexLM` via the local Codex CLI.
  Each candidate needs a ChatGPT subscription, confirmed included usage and an isolated,
  tool-free thread. By default the adapter also requires confirmation of no spendable credits.
  See [scope, terms and credit risks](rlm_harness/community/README.md#codex-scope-and-costs)
  and the [example](examples/codex_lm.py). Like other community-only routes it can be withdrawn
  in a minor release. DSPy's `openai-codex:` provider is unchanged.

- [Runnable examples](examples/README.md) include the same validated summary on each
  subscription. Offline tests exercise every example and both roles on mixed routes.
  [Manual CLI probes](docs/VERIFY.md) inspect the actual outgoing requests on a local receiver.

### Fixed

- DSPy 3.5.1 changed how the planner prepares its inputs, which broke request measurement
  with `TokenBudget`. The compatibility layer handles both 3.5.0 and 3.5.1. It also keeps
  nonfinite exception arguments recoverable and rejects non-JSON `SUBMIT` payloads on both
  runners. The runner recovery test now simulates a missing copy without deleting an installed file.
- Claude subqueries beginning with a slash could load a built-in skill or receive a local
  command error. The adapter now sends them as text, disables slash commands and tool
  search, stops on unexpected tools or MCP servers at SDK initialization, and checks for a
  late-set Anthropic API key before each query. Community adapters reject invalid deadlines
  before starting work. [Timeouts and environment settings](rlm_harness/community/README.md#environment-variables)
  are documented per role.
- Example traces use unique run IDs, exports only read the current run, and memory cleanup
  leaves earlier notes alone. The research example ships a reference note and a matching topic.

### Upgrading

- `codex/` now selects the community route. If you used that prefix for a custom endpoint,
  pass the LM directly to `configure(main_lm=...)` or `configure(sub_lm=...)`.
- Review your agreement and account settings before using Codex. The adapter checks available
  usage before each turn. It cannot reserve quota or guarantee zero charges. It never falls
  back to an API key.
- `RLM_REQUEST_TIMEOUT` still limits individual HTTP attempts on ordinary DSPy models.
  To set a community route's deadline, inject its adapter with `timeout_s=`. This deadline
  includes time spent waiting for a slot.

## [2.5.0] - 2026-12-15

A trace now shows each finished iteration while the run is still going, so a watchdog or a progress display can follow a run without waiting for it to end.

### Added

- **A `turn_output` event for each finished iteration, written live.** `main_step` is written only after the run returns, so a reader tailing the trace saw nothing of a run in flight, and a watchdog looking for a dead sandbox's repeated errors never fired. `turn_output` is written when the next predictor call of the iteration's attempt starts, about a millisecond after its code returns, with `attempt`, `turn`, `call_key`, `output_sha256`, `output_chars`, `output_head` (the first 200 characters) and `code_sha256`. The hashes cover exactly the `output` and `code` the iteration's `main_step` carries, also for an iteration a history policy compacted. `EVENT_TURN_OUTPUT` names it. Additive within `rlm-harness/trace/v2`.
- The guide has a section, "Live events and the record", with a table of the names around an iteration (`turn`, `iteration`, `call_key`, `step_id`, `main_step`).

### Changed

- **Breaking for a caller that passes `history=`: `RLMTask.arun` refuses it.** dspy 3.5 reads a `history` argument out of the inputs and puts its events before the run's own iterations. `arun` passed it through without meaning to: 2.0.0 refused `history_processor` and an input field named `history`, and missed this argument. The trace never recorded that history, so no request of such a run could be re-rendered (every action call came out `verified: false`), and 2.4.0 dropped `variables_info` from its events, so the planner saw an earlier conversation's iterations without the variables they had worked on. Pass an earlier conversation as an input field instead, which the trace records like any other input. `compile_task` refuses an example whose inputs include `history`, for the same reason.

### Upgrading

- **`turn_output` is a progress signal, not a record.** It has no full text, a retried attempt keeps its own, and an iteration that ends with a SUBMIT has none. For investigation, training data or re-rendering, keep reading `main_step`, `extract` and `final`. The exports already ignore it.
- **Breaking: a call that passes `history=` to `arun` now raises `ValueError`.** Move the earlier conversation into an input field of the task's signature, such as `conversation: str`; the error message says the same. This breaks a call that used to run, in a MINOR release. It ships here rather than in 3.0.0 because the kit never meant to accept the argument, no run that used it produced a trace that could be re-rendered, and none of the downstream projects that tested this release passes it.
- A trace recorded by 2.5.0 has more events than the same run under 2.4.0, so `step_id` values after the first `turn_output` are higher. Order and join on `turn` and `call_key`, which do not change.

## [2.4.0] - 2026-12-14

A planner request no longer repeats the input variables once per earlier iteration, so a long run stops growing by them on every step, with or without a history policy.

### Changed

- **An earlier iteration is shown without its `variables_info`.** dspy 3.5 replays each earlier iteration with the `variables_info` it was shown, so every request carried each input's name, type, length and preview (up to 1,000 characters) once per finished iteration. `history_policy` could not remove them: a view replaces an iteration's reasoning, code and output, not the inputs it was shown. A downstream run measured 104k tokens at step 84 under `KeepLatest`, where rlm-harness 1.26 sent about 55k. Now only the current call carries `variables_info`, and each earlier iteration keeps its `iteration` label, which `read_iteration(n)` reads. This applies to every task, so a task with no policy and no `turn_note` no longer sends exactly what dspy builds. It also applies to the program `compile_task` hands GEPA, so its rollouts and the holdout scores measure the request `arun` sends.
- A run's requests differ from 2.3.1's from the second action call on, so its `messages_sha256` values are not comparable with 2.3.1's. A dataset should not mix the two layouts in one training set.

### Added

- **`rlm_setup.history_inputs`**: the action inputs each earlier iteration carries in the planner's history, `["iteration"]`. `export_sft_turns(render="adapter")` reads it, and renders a trace without it, recorded before 2.4.0, the way it was sent, with `variables_info` on every earlier iteration, so such a trace still verifies. Additive within `rlm-harness/trace/v2`. From 2.4.0 on, a trace whose `history_inputs` names a layout the running version cannot rebuild is skipped and counted in a warning, as a 1.26 trace is, instead of being rendered wrong.

### Upgrading

- **Export a trace recorded by 2.4.0 with rlm-harness 2.4.0 or later.** An older kit does not read `history_inputs`, renders such a trace in the 2.3 layout without an error, and most of its calls come out `verified: false`. A consumer that keeps unverified rows would train on requests no planner was sent. Pin the export environment to at least the version that recorded the traces.

## [2.3.1] - 2026-12-13

An output model's validators run once per SUBMIT again, so a validator that refuses a set number of times behaves the same under a recorder.

### Fixed

- **The kit no longer parses a rejected SUBMIT a second time.** 2.3.0 parsed a rejected SUBMIT's values again to find the failed fields and any `SubmitRefusal`, which ran the output model's validators twice. A validator with a refusal budget, such as one that refuses an inconclusive answer twice and then lets it stand, spent it twice per SUBMIT: a SUBMIT it should have refused was accepted, and with a budget of one the refusal was recorded as `submit_type_error` instead of under the validator's reason. The kit now reads the exceptions dspy's own parse raised, so the validators run exactly as they do without a recorder.
- **A rejection whose failed fields the kit cannot read logs a warning.** It is still recorded as `submit_type_error`, without `detail.fields`, which happens only if dspy stops parsing each field through the function the kit watches.

## [2.3.0] - 2026-12-13

The kit records every SUBMIT dspy rejects, so a rejected SUBMIT never reads as a clean training target, and a task can refuse a SUBMIT under its own reason code.

### Added

- **A rejected SUBMIT is a `validator` / `validation_feedback` correction of the planner call that made it**, with `applied: false` at `turn` scope. dspy checks every SUBMIT and hands a rejection back to the planner as that turn's output, and until now nothing recorded it: a trainer read the rejected SUBMIT as a clean target unless the task recorded it itself. The reason is the kit's own per check: `submit_not_dict`, `submit_missing_fields` or `submit_type_error`, with the field names in `detail` and never the values. A trainer that already drops calls with validator feedback needs no change.
- **`SubmitRefusal(message, reason=, detail=)`**: raise it from a validator on the output model to refuse a SUBMIT under your own reason code. The planner reads the message, and the kit records the refusal under that code. A SUBMIT that is refused and also invalid in another way records both its refusal and one `submit_type_error`. To find the failed fields and the refusals, the kit parses a rejected SUBMIT again with dspy's parser, so an output model's validators run twice for a rejected SUBMIT.
- **Each attempt records the kit's own SUBMIT check**: a `correction_check` by `validator` with `detail: {"checker": "submit"}`, `completed: false` when the attempt starts and `completed: true` when it returns. A run that was checked and had nothing rejected now differs from a run nobody checked, and a trace without the check predates 2.3.0.
- The guide's "Recording corrections" section says to filter on `actor`, `kind`, `applied` and `scope`, and to use reason codes for counts and exceptions.

### Upgrading

- A task that records its own SUBMIT rejections, for example from a wrap validator on its output model, should stop doing so in the same change, or each rejection is counted twice. Raise `SubmitRefusal` for a refusal of its own instead.

## [2.2.1] - 2026-12-13

A `code_raw` that differs from `code` only in whitespace no longer reads as a repair, and a fenced block dspy took out of longer text reads as a content change.

### Fixed

- **`run_corrections` and the export derive a code repair only where dspy changed the code.** 2.2.0 derived `adapter` / `format_repair` / `code_fence_strip` from every `code_raw`. dspy strips surrounding whitespace before it looks for fences, so a reply that ends in a newline records a `code_raw`, and on real traces almost every one differed only that way: a filter that drops format repairs dropped about half of all action turns. Such a turn now has no derived correction. `code_fence_strip` is derived when dspy removed only the fence lines around the code. When dspy took the first fenced block out of a longer text (text before the fence, a second block, or a fence inside one of the model's own string literals), what ran is not what the model wrote, and the turn gets `adapter` / `content_change` / `code_fence_extract`. The trace is unchanged: `code_raw` is still recorded whenever it differs.

## [2.2.0] - 2026-12-13

A run's trace can now say what changed, repaired, judged or rejected the model's output, where in the run that happened, and who checked, so a trainer can filter targets on facts rather than excluding whole runs.

### Added

- **`record_correction(actor=, kind=, reason=, applied=, scope=, artifact=, detail=)`** writes a `correction` event. `actor`, `kind` and `reason` are open codes; `applied` says whether a value carried forward differs from what the model produced. The kit decides the location when the event is written: during a planner call or the REPL execution of its code it is `turn` scope, with the attempt and the call's `call_key`; elsewhere in an attempt it is `attempt` scope; after the run returns it is `run` scope; and `scope="artifact"` names something the application made from the run. A requested scope the kit cannot establish is recorded at the one it can, with `requested_scope`. It returns `None` when there is no active or open recorder, `strict=True` raises instead, and `recorder=` names one. `detail` is JSON metadata of at most 2048 characters.
- **`record_correction_check(actor=, completed=, scope=, artifact=)`** writes a `correction_check` event, so a checked run with nothing to correct differs from a run nobody checked, and an interrupted check from a finished one.
- **`run_corrections(events)` and `run_corrections_by_run(events)`** read a run's corrections and checks back, and add the repairs the kit already records on each call: `parse_wrapped` as `adapter` / `format_repair` / `brace_wrap`, and `code_raw` as `adapter` / `format_repair` / `code_fence_strip`. These derived entries also come from traces written before 2.2.0.
- **`export_sft_turns(render="adapter")` puts `provenance` on every record**: `known`, and the run's corrections grouped as this call's (`turn`), the rest of this attempt's, other attempts', `artifact` and `run`, with the run's `checks`. A record also carries its `call_key`. `export_actions` adds `call_key` and, when there are any, `corrections` to a planner record, and `export_counterfactual_extracts` adds `provenance` with an empty `turn`. The default `render=None` export is unchanged.
- **Trace fields, additive within `rlm-harness/trace/v2`**: the `correction` and `correction_check` events, `provenance: 1` on every `run_start`, and `call_key` on each `main_step` and `extract`. A trace without `run_start.provenance` reads as `known: false`.

## [2.1.1] - 2026-12-11

`ClaudeAgentLM` no longer lets the connectors of the user's claude.ai account into its calls, and the guide says what a history policy costs and changes.

### Fixed

- **`ClaudeAgentLM` loads no MCP server, the connectors of the user's claude.ai account included.** `setting_sources=[]` keeps the user's settings and MCP servers out of a call but does not reach those connectors, which the CLI could load on its own and describe to the model from a call's second round on. Every call now passes `--strict-mcp-config` with no `--mcp-config`, through `extra_args`, which the `subscription` extra's floor (`claude-agent-sdk` 0.1.61) already supports. Only the subscription route changes.
- **The guide's history policy section says what a policy costs and changes**: a compaction costs the prefix cache, a turn note changes its call's system message, `read_iteration` is recorded and counted as a tool call and changes the toolset a `compiled_instructions` artifact is checked against, and `export_sft_turns(render=None)` does not export what the model saw under a policy.

## [2.1.0] - 2026-12-10

A task can now change what each planner call is shown of its earlier iterations, and the trace records what was sent, so the export still rebuilds every request byte for byte. Type checkers see the lazily exported names as their real types.

### Added

- **`RLMTask.history_policy`** (or `history_policy=` on the constructor): a `HistoryPolicy` picks, before every `generate_action` and `extract` call, which finished iterations to show and how, for that call only. dspy's own history stays complete. Two are built in: `KeepLatest(keep, block)` keeps the latest `keep` iterations whole and compacts older ones in whole blocks, so the start of the request changes once per block. `TokenBudget(max_tokens, keep, block, counter)` fits the whole request, measured as it would be sent, compacting the oldest iterations first. A compacted iteration keeps its reasoning and shows one-line notes, carrying its number, in place of its code and output.
- **`read_iteration(n)`**, a tool added whenever a policy is set. It returns iteration `n` in full, including one the view compacted or left out. `n` is the `N` of the iteration's `N/max` label.
- **`RLMTask.turn_note(call, turns)`**: override it to send a note with one call, in a `turn_note` input field the request describes as information rather than an instruction. Later calls do not see it.
- **`Keep`, `Replace`, `Synthetic`, `Turn`, `ViewCall`, `compact_turn` and `HistoryViewError`** for writing a policy of your own. A view keeps, replaces or adds events and leaves others out. On the extract call it must show every iteration in order, because extract numbers its steps by position.
- **Trace fields, additive within `rlm-harness/trace/v2`**: `rlm_setup.history_view` (the policy's `name`, `version`, `params`, and each distinct replacement text once as `patches`), `view` and `turns_finished` on each call a view changed, `turn_note` on a call that carried one, and a new `view_error` event. `export_sft_turns(render="adapter")` rebuilds a viewed call from its recorded view, never by running the policy again, and verifies it against `messages_sha256`. rlm-harness 2.0.x reads these traces and reports the calls a view or a note changed as `verified: False`.

### Changed

- **A history policy that raises or returns a view the kit cannot send, or a `turn_note` that raises or returns something other than a string, ends the run with `HistoryViewError`** after writing the `view_error` event. `arun` does not retry it, because the same history fails the same way.
- **`export_counterfactual_extracts` skips a run under a history policy** and counts it in its warning: the real extract call would have been shown the policy's view, which the trace cannot produce for a call that was never made.

### Fixed

- **pyright and IDEs see `RLMTask`, `configure` and the other lazily exported names as their real types**, through an `if TYPE_CHECKING:` block that never runs, so `import rlm_harness` still does not import dspy. Before, pyright typed each lazy name as the union of everything `__getattr__` returns, and `class T(RLMTask)` failed with "Argument to class must be a base class" (#3).

## [2.0.0] - 2026-11-18

**rlm-harness 2.0.0 runs on dspy 3.5 only (`dspy>=3.5.0,<3.6.0`).** dspy 3.5 no longer installs litellm, refuses or drops some options on its native engine, made the planner's request a multi-turn chat, renamed the planner's reasoning field on the wire to `plan`, and runs setup executions of its own in the sandbox. The kit builds its LMs for that engine and refuses any option it would not send, keeps an explicit `plan` on every model, records and re-renders the multi-turn request byte for byte, and accounts for dspy's sandbox setup. Every compatibility path for earlier dspy is gone. This release also adds `AntigravityLM`, a community route on Google's `agy` CLI.

### Breaking

- **dspy 3.5 is required**, and litellm is no longer installed with it. A model string dspy's native engine cannot route (`vllm/`, `sglang/`, `lmstudio/`, `nvidia_nim/` and others; `azure/` is routed natively) and `"engine": "litellm"` in a role's kwargs need the new `rlm-harness[litellm]` extra; `configure()` raises `ImportError` with that hint without it.
- **A `base_url` LM is built for dspy's native engine.** `configure()` no longer sets `custom_llm_provider="openai"`: the model string is the dialect's prefix plus the served id (`openai/` by default), with `model_type="chat"` and `engine="lm15"`. One leading `openai/` is still removed, so the configured model names work as before. `custom_llm_provider` in a role's kwargs is refused with a pointer to `endpoint_dialect`.
- **The default `openai` dialect sends the token cap as `max_completion_tokens`**, where 1.26 sent `max_tokens` through litellm. vLLM 0.32.0 honours either field; a server that ignores `max_completion_tokens` needs `RLM_ENDPOINT_DIALECT=vllm`, which sends `max_tokens`.
- **`openai/` and `azure/` model strings without a `base_url` go to the Responses API**, dspy 3.5's default for them (`model_type="auto"`). Pass `"model_type": "chat"` in the role's kwargs to keep Chat Completions.
- **Options dspy's native engine would not send are refused at `configure()`** instead of reaching the wire: `top_k` (which the native engine would leave out of the request), `extra_body`, `thinking_token_budget`, `chat_template_kwargs`, `enable_thinking`, `min_p` and `repetition_penalty`. The guide's `extra_body` recipe for a thinking budget now adds `"engine": "litellm"` (with the `litellm` extra), which sends `extra_body` keys raw as before.
- **The planner's reasoning field is `plan` on the wire**, as dspy 3.5 names it, and the kit keeps it on every model, including the reasoning models for which dspy would otherwise drop it. Scripted planner turns may be written with `plan` or `reasoning`.
- **`adapter="default"` is dspy's default `XMLAdapter`** (with the JSON fallback off), not a `ChatAdapter`. `prompt_record.adapter_identity(None)` records `xml`.
- **The trace records the 3.5 request.** `rlm_setup.lm.model` is the model string the kit built (`openai/<id>`, `hosted_vllm/<id>`), not the configured id. `rlm_setup.predictors` records each signature as the adapter received it, so the planner's fields are `history`, `variables_info`, `iteration`, `plan` and `code` where 1.26 recorded `variables_info`, `repl_history`, `iteration`, `reasoning` and `code`. `messages_sha256` hashes a different request than 1.26's, so its values are not comparable across the two versions. All of these stay within `rlm-harness/trace/v2`.
- **Exported `messages` are multi-turn for action calls.** `export_sft_turns(render="adapter")` returns the planner request as dspy 3.5 sends it: the system message, three messages per earlier turn, then the current user message. Extract records are still a system and a user message.
- **Traces written by rlm-harness 1.26 or earlier are not rendered.** `export_sft_turns(render="adapter")` and `export_counterfactual_extracts` skip them and count them in a warning that names 1.26.x as the version to export them with; `render=None` still reads them.
- **An artifact compiled under another dspy minor is refused** by `compiled_instructions`, with a message to recompile: dspy 3.5's planner protocol text differs from 3.4's. There is no override.
- **`testing.assert_task_repl_safe` checks six rules instead of four**: an input field named like dspy's runtime options (`interpreter_factory`, `history_processor`) or like a key dspy writes onto each history event (`history`, `variables_info`, `iteration`, `repl_entry`) is refused, as dspy 3.5 refuses it.
- **`ScriptedInterpreter` lists dspy's setup executions in `.setup_executions`** (`"bootstrap"`, `"import"`, `"inject"`), none of which takes a script step, and `.calls` holds each turn's code without dspy's rebind prelude. `.facade_installs` still counts bootstraps.
- **A `history_processor` passed to `RLMTask.arun` is refused**, because the trace rebuilds the planner's history from the recorded turns. So is an `interpreter_factory` (see Fixed).

### Added

- **`RLMConfig.endpoint_dialect`** (`RLM_ENDPOINT_DIALECT`, default `openai`): the wire a `base_url` server speaks, one of `openai`, `vllm`, `ollama`, `openrouter`, `groq` and `together_ai`. Each selects dspy's native preset for that server; `vllm`, `ollama`, `openrouter` and `groq` send the token cap as `max_tokens`, `openai` and `together_ai` as `max_completion_tokens`.
- **`RLMConfig.native_reasoning`** (`RLM_NATIVE_REASONING`, default off): let dspy handle the planner's reasoning field natively, which on a model dspy's catalog marks as reasoning-capable drops `plan` and sends a reasoning effort. `rlm_setup.native_reasoning` records the mode, so a dataset can keep one.
- **The `litellm` extra**, which installs `dspy[litellm]`.
- **`rlm_setup.lm` records the route**: `engine` (`lm15`, `litellm` or `custom`), `api_family` and `dialect` per role, and `dropped_keys` for an option the request left out. Additive within `rlm-harness/trace/v2`.
- **`scripted_lm(turns, adapter=...)`** writes the canned answers in another adapter's format.
- **`AntigravityLM`**, a community route that runs a role on a Google Antigravity sign-in through Google's own `agy` CLI in print mode, exported from `rlm_harness.community`. `RLM_MAIN_MODEL=agy/<id>` routes a role onto it. Google has not allowed this use in writing, so the route is not explicit and logs the one-per-process community warning, and it sits outside the SemVer promise. Google's FAQ says that wrapping `agy` inside third-party coding agents or applications is not supported under consumer plans; to use Gemini within Google's terms, use a Google AI Studio API key with the `gemini/` prefix instead. Each call runs a custom agent with no tools and none of the user's rules, takes the prompt on stdin, keeps the bill on the sign-in (`GEMINI_API_KEY` and `AGY_ADC_AUTH` are removed from its environment), and kills `agy` when nobody waits for the call. `community/README.md` quotes Google's pages and the guide covers its behaviour and gaps.
- **`rlm_harness/community/`**, one place for models that run on a vendor's consumer sign-in through the vendor's own tool, and the document to read before using any of them. `community/README.md` opens with what the kit does not promise: that a route keeps working, that it is affiliated with any vendor, or that it reads anyone's terms for you. Its table gives each route the vendor's own words, a link and the date they were read. `ROUTES` is the prefix table `configure()` routes `main_model` / `sub_model` by, so a new route is one entry there and needs no change to `runtime.py`. A route whose vendor has not explicitly allowed this use logs one warning per process the first time it is built. `ClaudeAgentLM`'s vendor allows its use in writing, so a run on it logs nothing new; `AntigravityLM`'s has not, so it warns.

### Changed

- **The JSON adapter always sends a `json_schema`** built from the signature the prompt is rendered from (for the planner, `plan` and `code`), whatever dspy's catalog says about the model, on every route including the litellm engine and the community engines.
- **A reply with only a reasoning channel is promoted to its text** on dspy 3.5's typed response, so a reasoning model can still be the RLM root; the "carried no content" parse error and `parse_wrapped` keep working.
- **`rlm_setup.predictors` records each signature as `Adapter.format` received it**, `messages_sha256` hashes the OpenAI-style messages of the adapter's `Prompt`, `completion` and `reasoning_content` come from the engine's response, and `history_len` counts the planner's history events. A turn's own `max_output_chars` is recorded when it differs from the run's.
- **The turn-timeout restart replays all of dspy's sandbox setup** (the session bootstrap, `import dspy`, the injection of inputs JSON cannot carry), so a restarted sandbox keeps its dspy session.
- **`sandbox_sub_agents=False` also hides `provide_dspy`**, so no sandbox bundle is built and the sandbox is granted nothing for one. The `container` interpreter never offers sub-agents, because its Python has no dspy.
- **The sub-LM wrappers handle dspy 3.5's call shapes**: an lm15 `Request` prompt (recorded as its text) and the async seat, which a sub-agent built in the sandbox may use, are intercepted and recorded.
- **`ClaudeAgentLM` lives in `rlm_harness/community/claude_agent_lm.py`.** `rlm_harness.ClaudeAgentLM`, `rlm_harness.SUBSCRIPTION_PREFIX` and `rlm_harness.community.ClaudeAgentLM` all work. `rlm_harness.claude_agent_lm` is an alias of the moved module, so imports, attribute access and `monkeypatch` through it reach the real one; it stays for the whole 2.x series and warns nothing. The module's logger is now `rlm_harness.community.claude_agent_lm`, so a logging filter on the old name needs the new one. `configure()` now imports an adapter module only when a model string names its prefix; it used to import `claude_agent_lm` on every call.
- The warning `configure()` logs when `request_timeout_s` cannot reach an auto-routed role names the class each role was routed to, and no longer quotes a default deadline.
- **Community routes added after `ClaudeAgentLM` are outside the SemVer promise** (`docs/CONVENTIONS.md`): they are exported from `rlm_harness.community` only and can be withdrawn in a minor release if a vendor objects.

### Removed

- Every code path for dspy 3.4 and earlier: the `dspy.LMResponse` layout and pydantic copy branches of the sub-LM shims, the execution-instructions probe, and the legacy-LM cache gate.

### Fixed

- **`main_lm_kwargs` / `sub_lm_kwargs` on an auto-routed role now log a warning.** `configure()` does not build that LM, so the kwargs reached nothing, and the warning meant to say so fired only for an LM passed in by hand. It now also fires for a routed role and names the class it went to.
- The error `RLMConfig` raises for a refused `main_lm_kwargs` / `sub_lm_kwargs` key no longer says nothing records the override. The trace names such a key in `rlm_setup.lm.unrecorded_keys`; what it never records is the value, and the message now says that.
- **`AntigravityLM` guards `agy` from the moment it starts.** The kill on any exception now sits inside the `with` that owns the prompt file, directly after the process starts, so an exception can no longer leave `agy` running.
- **Where `AntigravityLM`'s prompt file goes is documented**: each call writes its prompt to a `tempfile.TemporaryFile` in `tempfile.gettempdir()`, deleted when the call ends and named while it runs on platforms other than Unix.
- **`RLMTask.arun` refuses an `interpreter_factory` keyword.** It reached `dspy.RLM.aforward` and replaced the interpreter the kit builds, and with it the insecure-sandbox guard and the turn watchdog. Choose the interpreter with `RLMConfig.interpreter` or `RLMTask(interpreter=...)`.
- **The `exec_duration_s` of a turn on the sandbox is recorded on dspy 3.5**, which runs each turn with a rebind prelude in front of the code the trajectory records.

## [1.26.0] - 2026-11-06

**`export_counterfactual_extracts` builds extract-fallback training samples from runs that ended by SUBMIT.** dspy sends its `extract` request only when a trajectory runs out of iterations, so real extract calls are rare in a corpus and mostly come from runs that failed. A run that submitted holds everything the same call needs: the extract signature in `rlm_setup`, the turns before its SUBMIT, and the values it submitted.

### Added

- **`export_counterfactual_extracts(runs, cut_back=(0,))`** returns one `kind: "extract"` record per successful SUBMIT trajectory and cut. `messages` is dspy's own `Adapter.format` over the recorded extract signature and the turns before the SUBMIT turn, or `n` turns earlier for each `n` in `cut_back`, and is byte for byte the request a real extract over that history sends. The assistant side is the adapter's formatting of the submitted values. Each record carries `assistant_source: "counterfactual_submit"`, `verified: None` (no request was sent, so there is nothing to check it against) and `counterfactual: {submit_turn, cut_back, target_source}`. `custom_types` and `adapter` work as in `export_sft_turns(render="adapter")`, and neither existing export changes.
- **`final.outputs`**: the output fields the program returned, by SUBMIT or by extract, as JSON in signature order, written when the kit captured the run's calls. A 1.25.0 trace has no `final.outputs`, so the export parses the SUBMIT turn's `FINAL: {...}` output instead (`target_source: "final_repr"`). When a value is not a Python literal, such as a pydantic model, it is read from the run's `result` event (`target_source: "result"`, the value after `output_model` validation), but only for a single-output signature, and only when that value, written as the parsed SUBMIT's repr, reproduces the `FINAL: {...}` line exactly. A value `output_model` or the JSON dump changed fails that check. A trajectory whose values cannot be read is skipped and counted in a warning.
- **`parse_wrapped: true`** on a `main_step` or `extract` whose reply had no outer braces and parsed only after `_LenientJSONAdapter` added them, whether the reply came in the content or in the reasoning channel. The model did not write valid JSON for the signature, and `export_sft_turns(render="adapter")` either uses that reply as written or renders the parsed values, so its records carry the same field for a consumer to drop or count. Absent when the reply parsed as written. Parsing is unchanged.

### Changed

- **`main_lm_kwargs` and `sub_lm_kwargs` refuse the keys that change where a run goes or who it calls as**, not only `api_key`, `base_url`, `custom_llm_provider`, `timeout` and `model`. Newly refused: every key in dspy's `CLIENT_KEYS` (`api_base`, `headers`, `extra_headers`, `extra_query`, `api_version`, `organization`, `project`, `azure_ad_token_provider`), litellm `completion()`'s `deployment_id` and `model_list`, `mock_response`, `engine`, and any key starting `aws_`, `azure_` or `vertex_`. With `base_url` unset, `api_base` (litellm's alias for it) sent the run to another endpoint, and the trace named `api_base` only in `unrecorded_keys`, never its value, so nothing showed where the run went. An `Authorization` header in `extra_headers` replaced the kit's key on the wire, `aws_region_name` moved a Bedrock call to another region, `azure_ad_token` replaced the key on an Azure call, and `mock_response` returned a canned answer without calling a model. A config that passes one of these now raises at parse time. A role that needs its own endpoint or headers gets an LM you build and inject with `configure(main_lm=…)` / `configure(sub_lm=…)`. Provider-specific kwargs outside the three prefixes are not caught. A test keeps the set a superset of dspy's `CLIENT_KEYS`, so a newer dspy that adds a client setting fails CI instead of letting it through.

## [1.25.0] - 2026-11-05

**The trace now records what each planner call was shown, and `export_sft_turns` can return the exact request.** dspy sends each planner turn as one single-turn request formatted by the run's adapter, plus one `extract` request when the iteration budget runs out. The trace used to keep only each turn's `{reasoning, code, output}`, so a downstream converter had to render its own multi-turn chat, which trained the model on a format it is never served, and the extract call left no record. Everything added here is optional payload within `rlm-harness/trace/v2`.

### Added

- **An `rlm_setup` event, once per recorded trajectory**, with the adapter and its class, the running dspy version, the budgets read back from the built program, `variables_info` as the model saw it, the task's input and output field names, the documented tools, and both predictors' signatures with the instructions they actually used, compiled instructions included. It also carries `inputs_sha256`, one digest per input over its full value, for dedupe and for checking a corpus against an evaluation set, and `lm`, the main and sub LM's model and sampling settings. `lm` records an allowlist of settings and lists any other key by name only, so no credential is written.
- **Per-call fields on `main_step`**: `iteration`, `history_len`, `messages_sha256`, `signature_sha256`, `completion` (the raw content string), `reasoning_content`, the `usage` of that call, `attempt`, `run_tag`, and `code_raw` when the code the model wrote differs from dspy's fence-stripped `code`. A value `rlm_setup` already holds appears on a step only when it differs.
- **An `extract` event when the fallback ran**, with the same per-call fields and the parsed `outputs`. `final.extract` says whether it ran.
- **`export_sft_turns(render="adapter")`** returns one record per action and extract call. Its `messages` are rebuilt by dspy's own `Adapter.format` and checked against the recorded hash (`verified`), the assistant side is the raw completion (`assistant_source` says when it had to be rendered instead), and `reasoning_content` stays a separate field. `custom_types=`, `adapter=` and `strict=` handle a type or adapter the trace cannot rebuild. The default export is unchanged.
- **`RLMTask(run_tag=...)`**, a caller's label stamped on every recorded call.
- `EVENT_RLM_SETUP` and `EVENT_EXTRACT` in `__all__`, and the module `rlm_harness.prompt_record`.

### Notes

- A field type whose schema has `$defs`, such as a pydantic model that nests another or `list[Flat]`, cannot be rebuilt from its recorded schema, because pydantic rejects references to definitions it did not generate. Pass the type in `custom_types` under its recorded annotation name; without it the export raises `RenderError` naming the type.
- Per-call `usage` is what the usage tracker gained while the call was open, so it also counts another run's calls when your own `dspy.track_usage()` spans concurrent runs.
- The parity tests capture each request with their own callback at the LM boundary and compare the export with it, across the json and chat adapters, action and extract calls, compiled instructions, a retry, and two runs under one recorder.
- Verified before release against a reasoning model served by vLLM, under both adapters: every exported record verified against the request that was sent, extract calls and a nested output type included, every call had non-zero usage, the reasoning channel was recorded, and no credential appeared in any trace.

## [1.24.1] - 2026-10-23

**The line a staged input adds to the instructions misled a model in two silent ways**: it let the
model read the text back into the input's own name, which dspy resets every step, and it said to
seek to an offset, which on multi-byte text lands short or fails inside a character. Both are
reproduced in a real sandbox and pinned by tests, and a live run on Chinese text followed the new
wording.

### Fixed

- **A staged input's instruction let a model lose the text one step after reading it.** dspy
  assigns every input at the top of every step, so `log = open(log).read()` held the text for one
  step and the path again on the next, where `log.find(...)` returned -1 without raising, while
  dspy's own prompt says state persists between steps. The instruction now says to keep the text
  under a new name. Reproduced in a real sandbox; not yet seen in a consumer's trace.
- **The same instruction said to seek to an offset, which breaks on multi-byte text.** A text-mode
  `seek` takes bytes, so a character offset lands short in Chinese text and 59 of 120 offsets raised
  `UnicodeDecodeError`. It now says that to jump to a position, open with `'rb'`, seek to a byte
  offset and decode, and gives the size in bytes as well as characters. Sequential reads in text mode
  are safe and are left alone, so a task that tells the model to open the file in text mode is not
  contradicted. The 1.23.0 measurements used ASCII only, which is why
  neither showed.

## [1.24.0] - 2026-10-21

**Three of this kit's own `record_tool_call` writers never said whether the call had succeeded**,
and a payload with no `ok` read as a DECLINE rather than as an unknown, so every successful skills
listing, skills read and sub-model consultation was recorded as the model's output being rejected.
A consumer measured its own `tool_declines` at 60 across 25 production runs where the truth was 12.
The writers and that reading both change here.

### Fixed

- **`list_skills`, `read_skill` and `model:<name>` record their outcome.** Why those three and not
  the others: `ok=` had only ever been written next to a refusal branch, and `skills.py` and
  `sub_lm.py` are exactly the two writer files with no `ok=False` site at all, so nothing in either
  file ever put the question in front of anyone. `read_skill` is the substantive one, because a hit
  and a miss wrote the same payload shape: a reader could tell neither that the read had succeeded
  nor that it had failed, and a miss IS a decline while a hit is not.
- **The guide advised passing `cause=result.cause` as "the cheapest insurance", and `payload_cause`
  has never read that key.** None of the 107 `record_tool_call` sites across five consumer
  repositories passes it, so nothing was broken and the fix is the sentence rather than the reader.
  The guide now names the three fields that are read, and says that a writer holding a
  `ModelToolResult` records its `ok`, `circuit_broken` and endpoint string rather than the derived
  word.

### Added

- **`CAUSE_UNKNOWN`, a fifth `payload_cause` value for a payload that declared no outcome.**
  `payload.get("ok")` returns `None` for a missing key and `None` is falsy, which is the whole
  mechanism: a writer who forgot the field produced a decline rather than an unknown. The precedence
  is untouched and unknown outranks nothing: `circuit_broken` still wins, then the endpoint keys by
  PRESENCE, and the new value is reached only when no `ok` key exists at all. It is exported from
  `rlm_harness.tools` alongside the other four, and taken straight from `trace` rather than through
  `tools.model`, because `ModelToolResult.cause` has a real `ok` bool and can never produce it.
- **`ToolWaste.unknown` and `compute_run_facts`'s `tool_unknown`.** Not a fifth OUTCOME: the count of
  calls whose outcome nobody recorded, which is why it rides alongside the four rather than folded
  into them. A non-zero `tool_unknown` makes every other count in that dict a subset of `tool_calls`,
  and makes `ToolWaste.wasted_share` a FLOOR rather than a value, since an undeclared call's duration
  counts in `total_seconds` and can never count in `wasted_seconds`. `RUN_FACT_KEYS` gains one name,
  which is the visible diff that constant exists to force.
- **Two structural gates in the suite, because the fix for three sites is not a fix for the class.**
  One asserts that every `record_tool_call` site in the package passes at least one of the keys
  `payload_cause` actually READS, which is the rule the three writers broke. The other asserts that
  every `make_*` tool factory either records a `tool_call` event or is listed as exempt with a
  reason, which is a rule nothing had asked before: the suite's only package-wide factory table asks
  whether a tool is TIMED, a different question, so one factory's silence had no stated reason at
  all. Both are AST walks and neither imports dspy.

### Changed

- **Reading an OLD corpus on this version moves numbers, and the movement is the correction.** A
  payload that counted as a decline now counts as unknown, so split a corpus by kit version before
  comparing any rate across one.
- **`make_schema_validator` and `make_json_schema_validator` state why they record nothing**, and
  the general rule they are instances of: the outermost callable the model invokes owns the
  `tool_call` event. 1.24.0 made the first of them record its own verdict and reverted inside the
  same release. It composes, and the common shape is a wrapper that runs the schema check first and
  then applies checks the schema cannot express, returning "Validation failed" for one of its own
  while the schema itself passed; a self-recording schema check writes `ok=True` for that call, so
  the trace would say the validation succeeded on a turn where the model was told it failed. One
  consumer's wrapper is called in 111 of 113 runs on its deployment and names its tool with the same
  `f"validate_{model.__name__.lower()}"` formula, so the two events would have merged into one
  `ToolWaste` with double the calls and a meaningless rate. There is no net code change here against
  1.23.0: the docstrings carry the reason, and a caller that invokes either one directly is told how
  to record its own verdict.
- **The absent-event invariant says the same thing about an absent FIELD.** `docs/INVARIANTS.md`
  already told a reader that a missing event is not a measured zero. This incident is that rule one
  layer in, so the existing bullet gained a clause rather than the file gaining a rule.

### Documented

- **`$TMPDIR` decides whether the staged copy is a disk file or a RAM one.** A consumer took 1.23.0
  into production and moved it to a real volume, because their container's `/tmp` is a tmpfs: the
  staging goes wherever `tempfile` points. It does not change the saving, one copy against the tens
  an inline literal costs, but on a memory-bound host, where that copy lands is the point of staging
  at all. The guide also records the right way to move it, per process at startup, rather than by
  reassigning `tempfile.tempdir` mid-run, which is process-wide and captures every other thread's
  temporary file while it is in effect.
- **The file handoff is measured on x86_64 as well, and the numbers are better there.** The same arms
  through the same deployed path, with every run's in-sandbox length and SHA-256 matching the host's.
  The 11.6 MB text read whole over four turns is 551 MB of tree RSS against aarch64's 540, within
  2%, and both 50 MB rows are LOWER: 835 MB read whole against 889, and 611 MB sliced against 712.
  The ordering holds on both architectures and the sliced row is cheapest on each, which is the claim
  that section rests on.

### Not yet

- **`payload_cause` still does not read `cause`.** That is a second change to the same contract in
  one release, and nothing passes the key, so widening the reader would buy nothing. The field stays
  unread and the guide says so.
- **Nothing the kit can run gates a consumer's own `record_tool_call` sites.** The two gates walk
  this package only. `CAUSE_UNKNOWN` is the whole mechanism for the downstream version of this
  omission: it makes the gap visible in the numbers instead of plausible.

## [1.23.0] - 2026-10-21

**A staged input can keep its text out of the prompt entirely**, its preview no longer copies the
whole file to show a few hundred characters, and the instruction it adds tells a model to seek to an
offset rather than to split by line. 1.22.0's `LargeText` was wrong in each of those three ways.

### Added

- **`LargeText(text, preview_chars=…)`, and `preview_chars=0` keeps an untrusted text out of the
  system message.** A staged input adds a line to that run's instructions, and that line quoted the
  head of the text, so a context that is a client's raw request put attacker-controlled bytes in a
  sharper injection position than a variable with no way to turn it off. Zero omits the quoted head
  entirely rather than quoting an empty string; the path and the character count still tell the
  model what the variable is. Per OBJECT, because trust belongs to the particular input: one staged
  input can be 0 while another in the same run shows a preview.

### Fixed

- **`read_file` on a binary file told the model nothing about whether to try again.** It returned
  `Read error for 'x.png': UnicodeDecodeError`, which reads like a transient fault, and a consumer
  measured 57 of 30,974 calls failing that way, 43 of them PNGs, with one file retried nine times
  inside a single run. The decode case is now split from the `OSError` case and says the reply will
  not change: `Refused: 'x.png' is not utf-8 text, so reading it cannot succeed.` A missing or
  unreadable file keeps its old wording, because that one can change between calls. The identical
  line was in `tools/edit.py` as well, found by grepping the shape rather than by a second report,
  and is fixed there too.
- **`LargeText.preview()` read the whole file to show its head**, in the one class whose purpose is
  not copying the text. Measured on a 20 MB text: a 40 MB allocation peak, two copies, against
  nothing measurable now. It reads from a text stream, which counts characters, so a multi-byte
  boundary still cuts where it should.

### Changed

- **The instruction a staged input adds says to seek to an offset**, and names splitting into lines
  as the thing not to do. Pointing `make_read_file_tool` at the permitted path, which this project
  suggested first, gives no gain at all: about the same peak as passing the text as a variable. Two
  structural reasons. It slices by LINE, so a context that is effectively one very long line comes
  back whole from a single call. And it reads the file on the HOST per call, paying the copy the
  staging exists to avoid. Offset reads inside the sandbox need no tool, which is why none was
  added.
- **`staged_instructions` no longer takes a `preview_chars` argument** and reads each object's own
  setting instead, so one untrusted input and one trusted input in the same run get different
  treatment. It is importable but was never in `__init__.__all__`.
- **`packaging` in `ci.yml` builds both artifacts and audits the sdist.** It ran `uv build --wheel`,
  so the sdist include list was exercised for the first time in `release.yml`, after the tag: a
  malformed entry reached a published release before anything packed it. The step now compares the
  sdist's top level against the declared list. What that adds over `tests/test_packaging.py`:
  declaring a path `.gitignore` matches leaves all of those tests green and fails the audit by
  name, because hatchling applies `.gitignore` on top of `include`.
- **`LargeText` is documented where a reader looks.** It shipped in 1.22.0 with a module docstring,
  a CHANGELOG entry and an example, and nothing in the guide, the layout table, the front page or
  the dspy-free module list. The guide section carries a consumer's figures: an 11.6 MB
  text costs 1194 MB of peak process-tree RSS as a variable against 516 MB read whole from a file
  and 492 MB read in 64 KiB slices, and a 50 MB control-byte payload 2843 MB against 795 and 671.
  Their worst case went from 5.2 GB to about 0.8 GB.
- **The staged file's directory mode is documented rather than left to be worked around.**
  `tempfile.mkdtemp()` already creates it at `0700` with nothing for group or other, and the file
  inside is `0400`. A consumer was overriding `tempfile.tempdir` process-wide to obtain that, which
  buys nothing and captures every other thread's temporary file while it is set. There is still no
  staging-directory argument: that is the shape that lets a caller value reach the granted path.

### Not yet

- **The mount has still not run on Windows or in CI.** It has now run on Linux aarch64, including a
  `sudo` path where the staging and the sandbox share a uid, and by hand on macOS. A container that
  runs the sandbox under a different user than the one that staged the file is the case to watch,
  since `0400` would then present as a mount failure rather than a permission error.
- **Nothing measures a payload much larger than 50 MB.** The consumer who has the workload tops out
  there, so the question stays open rather than answered by extrapolation.

## [1.22.0] - 2026-10-21

### Added

- **`LargeText`, a long input handed to a run as a file instead of a REPL variable.** dspy injects
  an input field into the sandbox as an inline Python literal and rebuilds it every turn, which for
  a multi-megabyte text costs tens of copies' worth of allocator and WebAssembly-heap growth: a
  consumer measured about 66x the payload in peak process-tree RSS for 11.6 MB, and an independent
  11-run corpus fits peak tree RSS at 446.8 + 81.4 per corpus MB. Staging the same bytes as a file
  costs about one copy: 318.4 MB of peak Deno RSS for a tiny file against 326.2 MB for the same
  11.6 MB text, or 0.71x the payload. Pass one where the signature declares a
  `str`; the model receives `sandbox_path` and reads the file in slices.
  **The bytes still reach the sandbox.** dspy's Deno side reads the whole file and writes it into
  Pyodide's filesystem, so the payload materialises once, and the saving is one copy against tens
  rather than one against none. Read it by `sandbox_path`: the host path does not resolve inside
  the sandbox, so sandbox code handed that one finds no file.
- **`make_model_tool(is_fast_fail=…)`, and the same argument on `make_harness_tool`.** The retry
  loop treated every exception from `chat_fn` as flakiness, so a failure that repeats by
  construction, an HTTP 400 or 401 from a wrong model or key, a reply cut at a fixed budget, a
  context-length refusal, was paid for twice and never reached the breaker. A matching exception
  now returns at once. The name and shape are `_retry.run_with_retry`'s `is_fast_fail`, so the kit
  has one concept for "this will repeat" rather than two, and it is a PREDICATE because the
  judgement cannot be written as a static `except (A, B, C):` and because `tools/` stays dspy-free,
  so the caller supplies it. Without it nothing changes.
- **`run_end.payload.rate_limits`**, the rate-limit reports the Claude Agent SDK makes during a
  subscription run. A subscription whose account has usage credits enabled switches to paid usage
  past the included limit with no prompt, and the SDK announces it on a message type the kit used
  to drop, so a bill was the first notice a host had. Entries carry `status`, `rate_limit_type`,
  `utilization`, `resets_at` and the `overage_*` fields, capped per run with the overflow counted
  under `rate_limits_dropped`. It records and stops nothing: see the guide's "Spending your own
  credits without meaning to" for what actually bounds the spend.
- **A second job in `declared floors`: the suite with every direct dependency at its floor**
  (`uv run --resolution lowest-direct`, Python 3.11). Reading the index says a floor can be
  resolved; it says nothing about whether the kit works on it, which is what every floor comment in
  `pyproject.toml` asserts. `lowest-direct` rather than `lowest`, because pinning transitive
  dependencies to their floors tests a combination nobody ships.

### Changed

- **`build_interpreter(read_paths=…)` grants the pyodide sandbox read access to named files**, and
  nothing else in the kit can reach it: only a `LargeText` among a run's inputs produces a path,
  constructing one needs host Python, and the name is generated so no caller value and no model
  output becomes part of it. A comma in the resolved path is refused rather than granted, because
  Deno's `--allow-read` takes a comma-separated list and misparses an entry containing one
  (`stanfordnlp/dspy#9749`). Any other interpreter kind refuses a read path instead of accepting
  one it cannot honour. A run that stages nothing grants nothing, which is every run before this.
- **The circuit breaker counts a fast-failed call**, and its message now says it counted calls that
  could not produce a usable result rather than invalid outputs. An endpoint error the caller has
  NOT classified still does not count, which is what the old exemption was written for.

### Not yet

- **No overage guard.** Stopping a run when the SDK reports overage needs the real event sequence,
  and nobody has observed one: whether the switch arrives as `status="allowed"` with
  `rate_limit_type="overage"`, whether an `allowed_warning` precedes it, whether it repeats per
  call. Recording them is what makes it observable. The event also arrives while the call
  that triggered it is in flight, so a guard would bound the next call rather than that one.
- **The planner parse-failure handler is upstream's, not the kit's.** `stanfordnlp/dspy#10676`
  catches `AdapterParseError` around both planner calls and records the turn as that turn's error,
  bounded by `max_iters`. A kit-side subclass would fork a fix that is already proposed, so 1.21.1
  shipped the diagnostic half and this release adds nothing.

## [1.21.1] - 2026-10-21

### Fixed

- **A failed parse quoted text the kit had written, not the model.** `_LenientJSONAdapter.parse`
  retries a brace-less body as `"{" + body + "}"`, and when that retry failed too, the error that
  escaped was the retry's, carrying the kit's own braces. A consumer read a quoted reply beginning
  `{We need answer with JSON` as a model emitting broken JSON; the brace was the kit's. The error
  now carries the reply as the model wrote it, and says that wrapping it was tried and failed.
- **"The turn produced no answer" and "the answer was malformed" read identically.** When a
  reasoning model leaves `content` empty, the adapter promotes `reasoning_content` so the turn can
  parse at all. Free-form thinking promoted that way then fails to parse, and the error described
  a malformed answer, which is a different event with a different cause. The promoted text is now
  marked, and an error about it says the reply carried no content. The marker is a `str` subclass
  rather than adapter state, because one adapter instance serves concurrent calls; a test pins the
  hop into `parse`, which is where the marker would be lost if dspy stopped passing the text
  through untouched.

Both of the above are diagnostics. Neither changes which replies parse. A consumer counted the
failures they surface at 2 runs in 890, 2 planner turns in 5303, and rarity is the argument for
getting the message right: whoever meets this next meets it once, with no pattern to lean on. The
same corpus had 4 turns reach the generation cap and parse cleanly, so reaching the cap is not the
signal it looks like.

### Changed

- **The `subscription` extra's floor is `claude-agent-sdk>=0.1.61`.** The reason is the floor
  itself, not anything the kit needs: 0.1.60 is yanked on PyPI, and its yank reason says the file
  would be deleted on or after 2026-09-19 to free project storage. 0.1.59 is yanked too, so 0.1.61
  is the nearest version that is not, and the suite passes on it. It also carries `RateLimitEvent`,
  `RateLimitInfo`, `RateLimitStatus`, `RateLimitType` and `ClaudeAgentOptions.max_budget_usd`.
- **The `jsonschema` extra's floor is `jsonschema>=4.0.1`.** 4.0 is yanked, for publishing an
  empty `requires-python`, which is also its yank reason. 4.0.1 declares `>=3.7` and the four
  tests that exercise this extra pass on it. The check below found it.

### Added

- **A test that the two declared versions agree**, `pyproject.toml` `[project].version` and
  `rlm_harness.__version__`. Both `AGENTS.md` and `docs/CONVENTIONS.md` state the rule and nothing
  enforced it, so a release could publish an artifact that misreported its own version, invisibly
  until someone compared a trace against an install.
- **A weekly check that every declared dependency floor is still published**
  (`.github/workflows/floors.yml`, `.github/scripts/check_declared_floors.py`). A yank is
  invisible to every install this repo performs: range resolution skips a yanked version, so a
  stale floor keeps every job green until PyPI deletes the file, months later and on a consumer's
  machine. The check reads the index per declared floor instead of installing anything, so the
  yank is the early notice, and it found both floor changes above. It reads the base dependencies,
  every extra and every dependency group, so a floor added later is covered without editing it;
  two offline tests pin that half, since a parser that stopped seeing a table would leave the job
  green and looking at nothing. A red is not urgent and never a rollback: resolution has already
  moved past the yanked version, so what is broken is the claim.

## [1.21.0] - 2026-10-21

**A run can remember.** The REPL forgets everything when a run ends, and until now a consumer that
wanted memory across runs had to bring a third-party package and wire it in as a tool.
`MemoryStore` is built in: one SQLite file, no extra, no service, and three REPL tools over it.

What sets it apart from a plain note store is that every item says where it came from, and the
label is enforced where it matters most. A model's own words are the cheapest thing to get wrong
and the easiest to plant, and a note written after reading a hostile page comes back in every later
run that searches for it. So a model can only ever write `inferred`, nothing written is ever
changed, and only the host can erase.

The store also organises itself, when the host asks: each item can carry a title, a summary, tags
and entities, written by a person or by a model pass that costs one call per short item.

### Added

- **`MemoryStore`, `MemoryItem`, `MemoryUnavailable` and `PROVENANCES`** (`rlm_harness/memory.py`,
  dspy-free, stdlib only).
  - Every item is labelled `observed` (the host took it from a source), `said` (a person wrote it)
    or `inferred` (a model wrote it). The host's code path chooses between the first two; the kit
    cannot verify that choice and the docs say so.
  - Never rewritten. `revise` adds a new item that points at the old one, and `retire` sets
    `valid_to` once. SQLite triggers refuse a stray `UPDATE`, `DELETE` or `INSERT OR REPLACE` on the
    item and label tables. This guards against a host's own SQL mistakes, not against someone
    holding the file.
  - **`purge`, host-only erasure.** It deletes items with their labels and index entries, then
    merges both indexes so the words leave the file too (a delete alone only tombstones them), with
    `secure_delete` on for every store connection so no earlier write left a copy behind, writes a
    content-free `purged` record, and never reuses an id, so a purged id in an old trace names
    nothing rather than something else. No tool reaches it. `secure=True` also runs `VACUUM`. The
    indexes use FTS5's `contentless_delete`, so the store needs SQLite 3.43 or newer, which every
    Python the kit's CI uses ships.
  - **Labels.** `label()` records a title, summary, tags and entities as rows of their own, and
    `labels()` reads the current ones: the latest `said` label outranks any `inferred` one, and a
    `said` clear lets the model's show again. `unlabelled()`, `label_counts()`,
    `note_distill_failure()` and `last_distill_error()` back a summarising pass.
  - Full-text search ranked by `bm25` over an item's text and its current labels, with a label hit
    above a text-only hit, filters for provenance, tags, entities and retirement, and `at=` for a
    point-in-time view. Chinese, Japanese and Korean are
    indexed as character pairs plus single characters, so a two-character word matches inside a
    longer run without a dictionary. Query terms are split the way the index splits text, so words
    carrying combining marks (Hindi, pointed Hebrew) are found whole.
  - One connection per operation, WAL mode and `BEGIN IMMEDIATE` writes, so one store can be
    shared across threads. The schema evolves by numbered steps counted in `PRAGMA user_version`.
- **`make_memory_search_tool`, `make_memory_get_tool` and `make_memory_note_tool`**
  (`rlm_harness/tools/memory.py`). Reading and writing are separate factories, so a read-only task
  leaves the note tool out. `memory_note` takes a text and an optional id to revise and nothing
  else, so the `inferred` label comes from the tool's shape rather than from a check. Each tool
  records an ordinary `tool_call` with the model's raw arguments and a new optional `memory_ids`
  payload field, which is additive under trace `v2`. Each returns a string and never raises on a
  model-controlled argument: a database failure comes back as `Memory error: <type>` and is
  recorded with `ok=False`, and an oversized argument (a list or dict measured by its JSON form)
  is recorded cut with its length. Each description states the cap its build enforces. Search rows
  carry the item's current `title` and `title_provenance`, so a model-written title is never shown
  under the item's own provenance.
- **`distill_pending`** (`rlm_harness/memory_tasks.py`, lazily exported). It labels queued items
  only when the host awaits it, at most 500 per call. A text up to `SHORT_LIMIT` (12,000) characters
  is one `dspy.Predict` call (`SummariseShort`); a longer one is an RLM run (`DistillLongItem`)
  reading the text in the REPL through a section map, and only that path needs Deno. Every call is
  shown the labels already in use, so related items converge. An entity is kept only when its name
  occurs in the item (for a long item, in the span its quote was found at), or when it is one of the
  names in use, so a text in one script can carry a name other items write in another. `run=` takes
  a JSON-in, JSON-out step runner (the default is `arun_step`; `subprocess_step_runner` runs each
  step in a fresh process through `run_in_subprocess`) whose payload names the item it labels
  (`item_id`), so a wrapper can show that item busy; `recorder_for` traces each item as its own
  run, and `should_stop` and `on_progress` make a pass stoppable and observable. A failing item
  stops heading the queue after three failures; a `run=` that raises `StepNotCounted` (a stopped
  call, an unreachable model) reports the failure without counting it. The labelling rules name the
  preambles they forbid in English and in Traditional and Simplified Chinese, and the dash glyphs.
  Title, summary and new tags follow `language`; an entity keeps the text's own spelling or a
  known name's, never translated and never glossed with a second name in brackets, because a
  translated name is not in the text and grounding would drop it.
- **Aliases.** `merge`, `unmerge`, `resolve`, `readings`, `aliases`, `entity_names`,
  `unseen_entities`, `mark_seen` and `entity_graph` on the store, with `fold_name` for the form names
  are compared in, and `align_pending` with its `AlignEntities` task.
  One entity written under several names (a variant, a translation, an abbreviation) is read as one
  everywhere: in labels, counts, the entities filter, and a query that is an entity name, which
  searches all its names. A person's decision about a name stands, an unmerge included, and a
  model's merge must name something it was asked about; a refusal says why. The pass makes one call
  per batch of names nobody has considered yet and marks them seen, so a growing store pays only
  for what is new.
- **Topics.** `create_topic`, `rename_topic`, `retire_topic`, `place`, `unplace`, `dismiss` and their
  readers on the store, `suggest_topics` and `topic_graph` (local, no model call), and
  `organize_pending` with its `OrganiseBatch` step (one `dspy.Predict` per round). A person's name
  for a topic outranks a model's, and a person's decision about an item and a topic stands, a
  removal included. The host judges every placement the model proposes, never files into a pair a
  person dismissed or took apart, opens a new topic only for two or more items and never under the
  name of a topic a person retired, and remembers what it left so the same leftovers are not paid
  for again until the topics change. `should_stop` is checked before each placement as well as
  before each call, and what a stop leaves unreached is not recorded as left. A host that keeps its
  own copy of where things are filed is asked before each placement (`on_place`, which may
  decline) and told what the pass takes back (`on_unplace`, `on_retire`).
- **Store lookups for a host.** With `MemoryStore(index_origins=True)`, `search` also matches an
  item's origin, so an address or a file name (CJK included) finds the item; it is off by default,
  because the kit's own origins (`model`, `run:<id>`) would otherwise answer everyday words;
  `MemoryStore(max_index_chars=)` caps how much of each text the index reads while the item keeps
  all of it; `find_meta(key, value)` finds the items carrying a host's own key in `meta`, for
  recovering after a crash between adding an item and recording it; `search_ids` returns the ids
  `search` would, in its order and under its filters, without loading any text, and with no limit
  by default (`limit=None`), for a host that bounds a scope itself; and `checkpoint()` retries the
  WAL checkpoint a purge could not finish and says whether it did. Migration step 5 rebuilds the
  item index for `index_origins` and `max_index_chars`.
- **Local similarity** (`rlm_harness/memory_vectors.py`, the `memory-vectors` extra).
  `MemoryVectors` embeds each item's title, summary and the head of its text on this machine and
  finds mutual near neighbours above a threshold (`similar_each` answers for many items from one
  load of the vectors); `suggest_topics(vectors=)` offers an item with no entities or tags the topic
  of the filed item it is most like, ranked below any label match. Two Chinese, Japanese or Korean
  texts must reach 0.90 rather than 0.86, because unrelated Chinese texts sit as close as 0.892 on
  the default model; in a mixed store that removed all 13 wrong links one threshold drew. A short
  CJK note is compared from about 14 characters. `download_model` fetches the pinned default,
  `multilingual-e5-small` int8, only when called, and refuses a file that fails its checksum. The
  vectors are plain BLOBs in `<store>.vectors.db`, so `purge` erases them without the extra.
- **Runs into memory.** `consolidate_run` (lazily exported) asks a model once what a finished run
  should leave for later runs. A fact is stored as `observed` only when it quotes a source the
  host trusts, evidence it passed or a result from a tool it named in `trusted_tools`, and the
  quote is found in that source's full text; the stored text is the source's own span. Every
  other proposal is `inferred`. REPL output is never a source, a `model:` tool's result, another
  model's words, never counts, and neither does a call that recorded `ok=False`. `render_run`
  and `run_sources` are its dspy-free half.
- **`compute_memory_use`** (`metrics.py`): the ids a run read, wrote, and read without naming
  again, an upper bound on what it read for nothing. The memory tools now record a `memory_op`
  field (`read` or `write`), an additive trace field, so the count survives renamed tools.
- `tools.grounding._find_span`, the literal half of `verify_quote`, returns the source's own span
  and refuses a quote under 20 non-space characters. It is private, shared by the passes that
  store what a model quoted.
- **`examples/memory_run.py`**: one live run over the whole arc, a host seeding `observed` and
  `said` items, the three tools in a task, `compute_memory_use` over the finished run,
  `consolidate_run` promoting a fact whose quote it found in the evidence the host passed, and
  `purge` taking one back out. It keeps its store outside the checkout, under `$TMPDIR` unless
  `RLM_MEMORY_DIR` says otherwise, and it prints the note tool's signature, since the absence of
  a provenance argument is the whole guarantee.

### Changed

- **The dspy floor is 3.4.1 (`dspy>=3.4.1,<3.5.0`).** dspy 3.4.0 leaves openai in `sys.modules`
  as a lazy proxy that loads the real module midway through importing a submodule; litellm's
  first import is `openai._models`, so with numpy installed `import dspy; import litellm` raised a
  circular `ImportError`, which `configure` swallowed, silently skipping litellm's transport
  setting. 3.4.1 keeps its proxies out of `sys.modules`. The kit has run on 3.4.1 since 1.16.0, so
  this needs no new code; a consumer still on 3.4.0 moves up one patch release.

### Not yet

A recall metric for `optimize.compile_task` is not built; the guide names what one would be
built on, `consolidate_run` and `compute_memory_use`, and why none ships yet.

## [1.20.1] - 2026-10-17

**An empty reply could come back as an answer.** The brace-tolerant parse wraps a completion in
braces to recover guided output that dropped them, and it wrapped an empty one too, which yields
`{}`. dspy reads that as an output field left unset and supplies a value for it, from a default, a
default factory, or an annotation that admits `None`, so a reply that said nothing was answered.

### Fixed

- **An empty or whitespace-only completion is never brace-wrapped.** Measured on dspy 3.4.0 and on
  3.4.1: an output field annotated `str | None` came back `None`, so the parse returned
  `{"payload": None}` with no exception raised and nothing recorded. The parse raises
  `AdapterParseError` now, which consumes a retry and can end the run. Only a field dspy will
  supply a value for ever got an invented answer, meaning one carrying a default, a default
  factory, or an annotation admitting `None`; any other output field raised before and still does.
  Where the invented answer was `None`, a task declaring an `output_model` already saw a failure,
  because `coerce_output` rejects `None`.

  **Known, and not fixed here:** stock dspy can reduce a brace-less completion to a FRAGMENT of
  itself, so a reply whose outer key is repeated inside its own value parses to the value nested
  under it. `docs/VERIFY.md` carries a command that shows it on a pinned dspy. That is dspy's own
  reading rather than something this kit adds on top. An `output_model` catches it when the
  fragment fails the model, and not when the fragment happens to satisfy it.

## [1.20.0] - 2026-10-17

**The optimizer loop closes.** A task can now be compiled against your own metric, measured
against a holdout before and after in one process, saved as an artifact that carries what it was
compiled against, and run again from it. `compile_task` was the one piece still raising
`NotImplementedError`, with the body it would run written in its own docstring; the pieces around
it are what a consumer would otherwise have to write, and what the kit can own without having an
opinion about anyone's task.

Three fields in the `compiled_instructions` event answered a question next to the one they
were named for. None of the three is reachable with an artifact 1.19.0 can write, and each becomes
live the moment something moves: a later kit adding or dropping a cap, a dspy renaming a
predictor, an artifact outliving the dspy that compiled it. That event exists because a later
reader is otherwise on a false premise about what the model was shown, so a field answering the
wrong question is the one defect it cannot absorb.

### Added

- **`optimize.compile_task` compiles, instead of raising `NotImplementedError`.** It runs
  `dspy.GEPA` over the task's own program and owns every piece of wiring a consumer would
  otherwise write: the reflection-LM check in the kit's words rather than dspy's bare
  `AssertionError`, the holdout measured before and after IN ONE PROCESS, and the save that
  carries a fingerprint so `RLMTask(compiled_instructions=…)` accepts the artifact back.

  **`delta` is `None` when no holdout was given.** Re-running a known artifact over the same six
  held-out examples in a later session scored 0.575 and 0.596 against a recorded 0.733, so session
  drift is the same order as the gain a compile earns. An absolute score from one session is not
  reproducible and only a paired difference is a result; a plausible-looking figure in that slot
  would be read as one by everyone who did not write it. `per_example` carries every score for the
  same reason: a mean that rises while one example falls is a different decision.

  **The program goes to GEPA unwrapped.** A wrapping module is where a consumer hangs its own
  tracing, and it costs them the artifact: dspy prefixes each predictor with the attribute it
  hangs off, so a state saved from a wrapper names `rlm.generate_action` and the load refuses it
  for naming no predictor the build has.

  **The metric stays the consumer's, and so does auditing the outputs.** A plausible quality
  signal measured on a real consumer corpus of 153 runs scored a perfect 1.000 on 151 of them,
  which gives an optimizer nothing to climb, and the cost axis that did have a gradient was
  satisfiable by writing less rather than better. `audit_outputs` is an optional callable run over
  the holdout on both sides, because two distinct ways of padding an output both held that
  corpus's metric at its ceiling and one was visible only by reading the prose. The kit cannot see
  that and does not pretend to.

  A held-out rollout that raises now scores `failure_score` and the run continues, counted per
  side in `failed_rollouts`: these rollouts sit outside `arun`'s retry, so one provider error on
  the last example used to discard a compile of several hundred metric calls. The artifact is
  saved between the two evaluations for the same reason, and a consumer's `audit_outputs` is
  guarded so it cannot discard the measurement either. A non-zero count makes `delta` suspect
  rather than wrong, and which side took it decides which way the difference moved.

  **A metric that RAISES on the trainset is refused before anything is spent.** It is probed
  against the first example with a stub prediction that records whether the metric read it,
  because `dspy.GEPA`'s constructor validates a metric's arity for free but not whether it can
  score THESE examples, and GEPA's own executor swallows the exception on the trainset side: a
  metric looking for a field the examples do not carry has every rollout scored `failure_score`,
  the optimizer gets no gradient, and the whole budget goes before anyone learns why. The
  recording is what makes the probe safe: a metric that raises without ever reading the prediction
  failed on the example and no prediction could have saved it, while one that read it first may be
  reacting to the stub, so the probe stays silent rather than refuse a working metric. Judging on
  the exception type alone refused both `pred.answer.strip().lower()` and `.get()` on a structured
  field, which are the most ordinary things a text metric and a schema'd one do. A metric that
  merely returns a flat zero is not caught here either, which is why "The metric stays the
  consumer's" above says to measure its spread before spending a compile on it. An unknown `auto`
  is refused there too, since dspy accepts any string in its constructor and raises `KeyError`
  from `compile()`, which is after the holdout.

- **`optimize.trainset_from_traces` builds a trainset out of runs this kit already recorded.**
  The questions people actually asked beat ten someone wrote by hand, and they are already on
  disk. What is not on disk is whether each answer was good, so `label` is the consumer's: it
  takes a run's events and returns the gold value, or `None` to drop that run. This kit emits
  trajectories and never reward, and that boundary is the whole shape of the signature.

  **The filter is the result's other half, and the default is not conservatism.** A real corpus of
  161 runs, the same one counted whole rather than the 153 that finished, carried 8 that failed
  before the planner ever returned a prediction, and such a run has ZERO `main_step` events,
  because the kit records the main trajectory off that prediction and there was none. So it is
  indistinguishable from a run that finished instantly, and a trainset built without the turn
  check teaches an optimizer that dying early is cheap. `TrainsetBuild` carries the drop counts by
  reason, because a build that silently returns 153 of 161 is a corpus-validity question nobody
  asked.

  `inputs` takes field names or a callable, because consumers do not agree on where the input
  lives: across five real ones it was `meta.task`, a JSON blob at `meta.event`, and `meta.lead`.

- **`optimize.audit_instruction` reads a compiled instruction for what the score cannot see**, and
  `compile_task` reports it without being asked. Two things, both from the same measured compile:
  the trainset answers an optimizer wrote into the instruction to get those examples right, and
  the capabilities it dropped on the way.

  **The holdout is the control, not a nicety.** Trainset hits alone cannot tell memorisation from
  a matcher firing on ordinary language; running the same match over answers the optimizer never
  saw is what separates them, and `memorised` declines the claim when both sides hit. It is `None`
  when the control could not have fired at all, which is not the same as a clean result:
  `controlled` asks whether any held-out example carries an answer long enough to match, not
  whether a holdout was passed, and `capabilities_checked` says the same for an empty
  `capabilities_lost`. `predictors` names which ones were read, because every predictor is read
  rather than the planner alone: GEPA moves one component at a time, so an `extract`-only compile
  would otherwise look pristine with the gold answer verbatim in it. The run this comes from put
  four of ten trainset answers in and none of six held-out ones, and it is the zero that makes
  the four mean anything.

  **Capabilities are matched against several wordings, never one phrase.** A literal check over
  the shipped phrases reported five of seven guardrails deleted when one had gone, because a
  substring matcher on deliberately rewritten text answers "gone" for every rewrite. Pass a name
  mapped to the wordings it can take. Verbatim answer matching makes the memorisation half a lower
  bound, which is stated in the docstring rather than hidden: a paraphrased answer is not
  detectable, and that is the same limit, pointed the other way.

- **`budget_unrecorded`**, and `budget_changed` is now compared per cap and only where both sides
  carry it. A cap the record lacks has not moved, it is unknown, and reporting it as moved was the
  one-sided derivation this path had already got wrong once in `unchecked`. An uncomparable record
  answers `None` rather than an empty list, which is the same absent-versus-measured distinction
  `task_instructions_changed` makes.

- **`unused_predictors`**, naming the state's predictor keys this build does not have. Absence
  from `applied` had three causes a reader could not separate: the file carried no text for that
  predictor, the text was identical, or the file names a predictor that is not here. The all-miss
  case was already its own refusal, so what was invisible is the partial overlap.

- **`running_dspy`**, beside the `compiled_with_dspy` read off the file. The claim that an
  artifact's copy of dspy's protocol text still matches was checkable only by inferring from the
  declared bound. `trace.py` is dspy-free by invariant and cannot read a version; `task.py`
  already imports dspy, so the event is where it belongs.

### Changed

- **`exact_field_metric` raises instead of scoring zero when the EXAMPLE lacks the field.** The two
  are not the same thing and only one of them is worth paying for. It composes with this release's
  own default: `trainset_from_traces` stores a non-dict `label` return at `example.label`, so
  `exact_field_metric("answer")` over that trainset found nothing on any example and returned a
  flat zero, which gives GEPA no gradient and costs the whole budget to discover. Return a dict
  from `label` to name the field, or name it in the metric.

Additive within `trace/v2`, and no public name moves: nothing renamed, nothing removed, no
declaration field or refusal changed. The one behaviour change to a pre-1.20.0 name is
`exact_field_metric`, above.

## [1.19.0] - 2026-10-15

**An optimizer's instructions can now re-enter a run.** `dspy.GEPA` rewrites the planner's
instructions and `optimize.save_program` persists them, but `_build_rlm` rebuilt the signature
from `self.instructions` every time, so a compiled program had nowhere to go inside the kit's own
run path. That gap is what `docs/PROMPT.md` recorded as open work in 1.18.0.

### Added

- **`RLMTask(compiled_instructions=…)`**, also settable as a class field, pointing at what
  `optimize.save_program` wrote. The run then uses the optimizer's text, for whichever predictors
  the artifact changed: dspy's GEPA selects components round-robin by default, so a winning
  candidate that improved only `extract` is an ordinary outcome rather than a corner case.

  **Only the TEXT is taken, and the kit reads the state file rather than calling `rlm.load`.**
  dspy's loader restores the whole predictor, so a state file would otherwise be able to put
  few-shot demos the kit never built in front of the model and replace the planner's model and
  sampling parameters, overriding `RLMConfig`. The program itself is still built by `_build_rlm`,
  so the sandbox guard, the per-pass interpreter factory, tool timing and description
  normalisation all still apply. Accepting a caller's whole program would route every one of those
  around the kit, which is the hole `RLMTask(interpreter=…)` is careful not to open.

  **An artifact has to say what it was compiled against, and one that disagrees is refused rather
  than warned about.** An optimizer rewrites an instruction wholesale, and the string it rewrites
  ends with dspy's rendered tool documentation, so what comes back is the optimizer's own account
  of the tools as they were with nothing to say which tools those were. Loading that into a build
  whose tools have moved tells the model about behaviour the code no longer has, and reading the
  artifact cannot detect it, because paraphrase defeats every substring check.

  **The question is therefore answered at save time.** `save_program(program, path, task=…)`
  records what the text was compiled against and `compiled_instructions` compares it, naming which
  part moved. Four parts are compared, chosen off the share table in `docs/PROMPT.md` because that
  is what measures which of them move: the signature, each tool's model-facing docstring, the
  output model's JSON schema, and what the sandbox tells the model its REPL can do. A reworded
  `Field(description=…)` moves the output contract with the signature string untouched, and that
  schema block was 36.9% of one measured task's instruction.

  **The task's own instructions and the budget caps are recorded and NOT compared**, because
  refusing on either would reject work that is still right: a typo fix, or an operator raising a
  cap. The load reports both differences into the trace instead, naming WHICH caps moved, since
  only `max_llm_calls` of them reaches the string. It reports any key that went uncompared too:
  a record written before a key existed says nothing about whether that thing moved, and neither
  does a build that cannot produce one.

  **Every disagreement is a refusal**, each naming what moved and the call that fixes it: a state
  with no record at all, one whose record disagrees, one holding an empty instruction, since an
  empty prompt is not a prompt, one that names none of this build's predictors, which is what
  saving the module that wraps the RLM produces, and a load that changes no predictor at all,
  because a silent no-op runs the shipped instructions while the caller believes otherwise.

  `compiled_instructions=""` means "run what this build ships", the way `tools=[]` means "no
  tools", so a subclass that declares an artifact can still be A/B'd against the baseline. That
  comparison is how anyone decides whether to keep an artifact.

- **`EVENT_COMPILED_INSTRUCTIONS`**, recorded when a run uses loaded text. It names the source,
  the kit and dspy versions that compiled it, whether the task's instructions moved and which
  caps did, which checked keys went uncompared because either side did not carry them, and which
  predictors it replaced with both lengths for each. 1.20.0 adds three more fields; see its entry
  above for what each one answers. Every later reading of that trace is otherwise on a false
  premise about what the model was shown, and nothing else in the file would say so. Additive
  within `trace/v2`, and `tests/test_contract.py`'s closed event set made adding it cost a
  visible diff, which is what that test is for.

- **`tests/test_skills.py` gates the KNOWLEDGE-only rule.** `docs/INVARIANTS.md` has always said
  `read_skill` executes nothing and expands nothing, and a mutation pass over that file found it
  the one mechanically-violable rule with no test behind it: making `read_skill` run a subprocess
  and append its output left the whole suite green. The rule is now an equality against the file's
  own text, which an exec or a link expansion fails by appending. The invariant keeps only the
  half no test can reach, that an untrusted skill's text becomes model context and is therefore a
  prompt-injection surface.

### Fixed

- **A `TypeError` from the compiled-instructions load no longer reads as dspy rejecting the budget
  kwargs.** The load ran inside that `try`, so the exception this path raises when the installed
  dspy exposes no instruction seam was caught by the budget handler, which logged a warning naming
  the wrong cause and flagged the configured budget caps as dropped when dspy had accepted
  them. The flag's only reader is a budget note written during a run, which this path never
  reaches, so what was wrong was the diagnosis a reader would act on.

### Changed

- **`docs/PROMPT.md` carries what the first compiled run actually did**, measured on dspy 3.4.0
  with a 60-call budget, a ten-example trainset and six held-out questions the optimizer never
  saw, against the tool descriptions as they stood before 1.18.0 rewrote them: the same task
  builds a shorter instruction now, so re-running will not reproduce the baseline. The held-out
  mean went 0.513 to 0.733, four of six improved and none got worse, and the instruction shrank
  by about two fifths.

  Reading the artifact says the rest, and the score cannot: four of the ten trainset questions
  have their answers written into the optimized instruction and none of the six held-out ones
  does, so the gain is carried by the general strategy it also learned while the instruction
  ships a crib sheet that can only mislead elsewhere. One capability left without anything
  noticing: `llm_query` is mentioned zero times after compilation.

  The guardrail check that found that had to be fixed first. Matching each guardrail's shipped
  phrase called five of seven deleted, including a SUBMIT contract the optimized text states in
  its own words, because a substring matcher on deliberately rewritten text answers "gone" every
  time. Matched as capabilities against several wordings, six of seven survive and one is gone.

  The figures carry their dspy version: 3.4.1 makes `InstructionProposer` the default and sends
  tool trajectories to the reflection LM as structured content rather than flattened
  placeholders, and upstream says results can differ from 3.4.0 even with the same seed. The
  declared bound stays `dspy>=3.4.0,<3.5.0`, because nothing here needs 3.4.1: a floor moves when
  the kit needs something that does not exist below it, which is how 3.3.1 was forced.

## [1.18.0] - 2026-10-15

**A tool's docstring is prompt text, and this kit had been writing it for Sphinx.** dspy renders
every tool's `__doc__` into the system message. On a two-tool kit task the rendered tool-doc block
was about two thirds of the whole instruction string.

Of the fourteen tools the kit ships, three had no model-facing docstring at all, so dspy rendered
the literal words `No description`. Of the eleven that had one, eight carried Sphinx markup and
ten arrived with a mid-sentence gap. Two of them carried thousands of characters of design
rationale.

One normalisation at the build seam, with no new config, plus a description for each of the three
that had none and a rewrite of the two that were wrong, takes that task's instruction string down
by about a third. No public name, trace field or declaration field
changes. `docs/PROMPT.md` is new, and is what to read before writing anything a model will read.

### Fixed

- **Sphinx markup and collapsed indentation no longer reach the model.** dspy takes
  `dspy.Tool.desc` from a tool's `__doc__`, renders one line per tool, appends the block to
  `generate_action.signature.instructions`, and the adapter puts that string in the SYSTEM
  message. Because dspy flattens with `.replace("\n", "  ")`, a docstring's own 8-space
  indentation became a ten-space gap mid-sentence, and inline literals passed through verbatim,
  so the model read

      Read lines ``start_line``..``end_line`` (1-indexed, inclusive; ``end_line=None`` means
                "to the end of the file") of a file at ``path``

  Normalisation happens once, at `RLMTask._build_rlm`, for the same reason `_ensure_tool_timing`
  does: a rule that depends on every author remembering is missing for someone, and a consumer
  whose tools delegate to these factories has no seam of its own.

  Whitespace collapses BEFORE the markup substitutions, which is what lets them see a literal or
  a role the author wrapped across two source lines. Both patterns exclude newlines deliberately,
  so running them first left `` ``very long\n    literal name`` `` untouched in the prompt: a
  defect a consumer hits and the kit's own docstrings happen not to.

  The seam rewrites only objects the kit owns, a `functools.wraps` wrapper marked `__rlm_timed__`
  or a pydantic copy of a `dspy.Tool`, never a caller's function. It therefore does NOT reach a
  `functools.partial`, a callable instance, a coroutine function, a `staticmethod` object or an
  `lru_cache`-wrapped callable: the shapes the timing seam skips too. `docs/PROMPT.md` says so,
  because "normalises every tool" would be a promise the code does not keep.

- **Three tools were offered to the model with no description at all.** `web_search`,
  `call_model` and `call_harness` each had their documentation on the FACTORY, which never reaches
  the prompt, and nothing on the closure that does. All three now carry one. `web_search`'s states
  its result cap, substituted from `max_results` at build time rather than written as a number a
  caller can change out from under it, and clamped at 1 because `normalise_search_results` appends
  before checking the cap, so a `max_results` of 0 still returns one result.

- **`verify_quote` and `grep_files` were 81% of the kit's whole model-facing text.** 6936 and 3816
  characters, 52.2% and 28.7% of the 13280 across all fourteen tools, every character re-sent in
  the system message on every turn of every run. The developer halves moved to the module
  docstring and the factory docstring respectively, neither of which a model ever reads.

- **Facts a caller acts on were wrong in the shortened descriptions, and are now copied from the
  code rather than from memory.** The worst of them is the one the old text had singled out as
  caller-critical: a coordinate-verified `verify_quote` MATCH returns neither a character offset
  nor a snippet, and the rewrite said the opposite.

  `grep_files` named an `"Invalid regex: ..."` sentinel the code never emits (it is
  `Invalid regex '<pattern>': <reason> at position N`), and described `max_results` as capping
  matching lines when it caps output ROWS, which in two of the three modes means whole files. Its
  no-match answer, a `"No matches for ..."` string rather than an empty one, was undocumented in
  both the old text and the new.

  `verify_quote` also named its refusal condition as digits and punctuation when the rule is
  digits and WHITESPACE, so a punctuation-only quote is searched like any other text, and it
  documented one refusal where the code has two with different messages. And it had lost the only
  documentation of `normalize_whitespace` and `snippet_chars`: dspy renders both into the REPL
  proxy signature, so the model can set them, and `normalize_whitespace=False` silently disables
  the coordinate path.

- **Two validators and a runner were telling the model to call them without saying how to read the
  answer.** `schema_validator` returns `"Validation successful."` or `"Validation failed: ..."` and
  its description quoted neither, while instructing the model to pass its JSON there before
  emitting a final answer. `run_command`'s error path returns `"Command error for '<cmd>': ..."`
  and its refusal `"Refused: ..."`, and the description named only "a short error/refusal string".
  Both now name their prefixes and both are checked against real calls.

- **A clamp must not rewrite the action.** The fix above for `grep_files`' model-controlled
  arguments normalised them in place, before `record_tool_call`, so a turn in which the model
  wrote `glob=None` was recorded as `glob="*"`. `docs/INVARIANTS.md` makes the JSONL trace the
  source of truth for replay and RL datasets, where a `tool_call`'s `args` IS the action, so that
  row taught a dataset an action the model never took. Worse, the call used to raise, so the
  regression traded a loud failure for a quiet falsehood. The normalisation now happens in locals
  and the raw arguments are what the trace records, which is the same line
  `docs/INVARIANTS.md` already draws for a tool's NAME.

### Changed

- **A two-tool task's instruction string is about a third smaller**, and the kit's share of it
  goes from roughly two thirds to under a half, counting the tool-doc block plus the interpreter's
  `execution_instructions` fragment and NOT the task's own instructions, which are the consumer's.
  This is text every consumer sends on every turn, so the saving multiplies by turn count.

  **Correctness cost characters back, and roughly a quarter of the catalogue is that cost.** Five
  descriptions had to be rewritten against the code: `verify_quote`, `grep_files`, `web_search`,
  `run_command` and `schema_validator`. An earlier pass reported a bigger cut from the shorter,
  wronger text. The trade is the right way round, because a shorter instruction that misstates a
  return value is worse than a longer one.

  **Figures in this entry are ratios on purpose, and the absolute ones are gone.** The exact
  per-tool lengths live in `tests/tool_description_baseline.json`, where a test compares them to
  the code on every run. A character count in prose measures something a release can edit, and
  the precise version of this paragraph went stale three times in one review: once silently,
  because a description grew by less than its own allowance, and once after a rounding pass that
  rounded the stale value instead of re-deriving it.


- **`docs/INVARIANTS.md` gains the rule and the measurement discipline behind it.** A tool's
  docstring is prompt text; the inner closure's is for the model and the factory's is for the
  developer; a bare public function handed over directly has no factory to hide behind, so its
  developer half goes in the module docstring; and when a tool needs more than its baseline to be
  USED correctly, the surplus is developer-facing by definition.

  A second entry records the discipline the whole change came out of. Nothing had ever printed the
  system message, which is why this went unnoticed. A GEPA study on this repo then scored its own
  trainset at a mean of 1.000 on the shipped instructions, so no gradient existed, while cost
  varied 3.3x in turns and 13.5x in wall clock across those same perfect runs: a metric at its
  ceiling and a metric that works look identical from the score alone.

### Added

- **[`docs/PROMPT.md`](docs/PROMPT.md), read before writing anything a model will read.** The one
  flat string and its owners, measured across five real consumer tasks: their `instructions`
  34.8-47.7%, dspy's fixed 1780 characters 17.0-35.8%, text interpolated from their own signature
  9.4-39.1%, tool descriptions 0-31.8%.

  It also covers which parts of dspy's REPL protocol cannot be replaced, which single fragment can
  and where it actually lands (index 288 of 1865, which is 538 characters BEFORE the first of the
  six rules, so it is the weaker of the two seams for contradicting one), three reproduced
  conflicts between that protocol and a consumer's own instructions, where skills manifests and
  MCP server descriptions arrive, and what GEPA rewrites and costs.

  **On what upstream does and does not say**, because the first draft of this got it wrong: dspy's
  RLM guide states the central fact in one sentence, that task instructions, output-field
  descriptions and tool docs are formatted into the action prompt and are the surface an optimizer
  tunes, and its API page adds that adapters place that string in the system prompt. Nobody here
  had read it. What upstream never states is the mechanism, that the text comes from a tool's
  `__doc__`, and no release note has mentioned any of it.

- **`tests/test_tool_descriptions.py` is the pin.** The count is deliberately not stated: it has
  gone stale twice in this entry alone, and a number nothing checks is the defect this whole
  release is about. Every tool the kit ships is built from
  an exhaustive table, deliberately not an exemption list, because an exemption list is what a
  future contributor adds themselves to; a new or renamed factory fails a MEMBERSHIP assertion
  rather than a count, which a rename satisfies.

  Three shipped producers come from no factory at all and so escaped the first version of this
  file: `list_skills` and `read_skill` from `load_skills_as_tools`, and the sub-LM tool
  `model_as_tool` builds, which the model sees as `query_<model name>`. Measured then: deleting
  `list_skills`'s docstring, and making the sub-LM tool's description optional, each left the whole
  suite green, so `No description` was still reachable in a prompt on the release claiming to fix
  it. They now have their own end-to-end assertion that the seam reaches them through a real
  built task.

  Also asserted: that normalisation is WIRED into a built task rather than merely correct, that a
  caller's own object is never mutated, that a sentence's content survives the transform, and that
  `web_search`'s stated cap equals the cap the build enforces at four different values.

- **Three more promises the code did not keep, two of them written by this release.**
  `web_search`'s new description quoted a `"Search error: ..."` prefix while the code returns
  `"Search error for '<query>': ..."`: the same defect as `grep_files`' `Invalid regex`, in the
  same module, found only because the sweep that was supposed to catch that class was itself
  checked for coverage. `grep_files` promised a string and never raising, and
  `grep_files(glob=None)` raised `TypeError`; it also answered `max_results <= 0` with the
  `"No matches for ..."` sentinel over a corpus that does match, which is a lie about the corpus
  rather than an empty result. Both arguments are model-controlled, so both are now clamped to
  what the description promises.

  **And the half that was missing: a description is held to the behaviour it describes.** The repo
  already asserted the real sentinel strings in one place and quoted them as prompt text in
  another, with nothing joining the two, so reverting any of the corrections above left the whole
  suite green. Every sentinel a description names is now checked in both directions against a real
  call; a quoted EXAMPLE is checked as a prefix of the real return; the two `verify_quote` MATCH
  shapes are checked to carry what the description says they carry; and the one number in that
  description is substituted from `_DEFAULT_SNIPPET_CHARS` rather than written out, which is the
  release's own rule applied to a module constant instead of a factory argument.

  **The sweep's own coverage is asserted too**, because a hand-built table drifts from the
  catalogue in silence and this one did: it covered four of the fourteen tools and one of
  `web_search`'s two sentinels, which is how `"Search error: ..."` sat in a prompt with four tests
  named "every sentinel" around it. Every catalogue tool is now either in the table or in a
  `_NO_SENTINEL` set that argues why it quotes none. `tests/test_repl_safety.py` had already
  solved this for the name rules; this is the same shape.

  Tool-level coverage was not enough either, since one row satisfied it while a second sentinel on
  the same tool escaped. So the sentinels a description quotes are now ENUMERATED from the
  rendered text by shape and each one is required to have a row, which means a new sentinel
  arrives already needing one. On its first run that test found a real gap: `run_command`'s
  description names `Refused:` and nothing exercised the guard that produces it.

  **Two limits are written down with it, because the claim is narrower than it reads.** The loop
  has three sides and two are asserted: quoted-in-a-description to returned-by-the-code, and
  in-a-row to named-in-the-description. The third, returned-by-the-code to
  quoted-in-a-description, is not, which is why three tools are EXEMPTED rather than covered while
  returning a sentinel their descriptions never name; each exemption now names the string it is
  blind to and a test keeps that naming true. And the enumeration reads QUOTED spans, so a prefix
  a description states without quoting is invisible whatever its shape, which no widening of the
  form list can reach. The open follow-up is to enumerate from the code instead, where the set of
  returned literals is closed: an `ast` walk over `tools/*.py` would have caught the defect that
  shipped from the other side, and it finds around ten returned prefixes that no description
  names at all, three of them success messages.

  The sentinels are found by reading each description rather than from a list, which went through
  three versions before it covered the forms this kit actually uses: a list of literals missed
  everything off the list, a colon-anchored regex missed every sentinel whose variable part comes
  before the colon (four of the catalogue's), and a marker-or-period rule missed a bare
  capitalised word (two more) while letting the gate be disarmed by the same edit it policed.
  Those forms are now listed as data in a test, and the limit is written down where it is read:
  the enumeration reads prose, so a sentinel in a form it does not recognise is invisible, and
  the way out is for a factory to declare its sentinels rather than for the test to parse them.

  The exemption control is a SHAPE rather than a list of literals, which its first version was:
  five of its seven patterns required a leading double quote, so a sentinel written in the kit's
  own `` ``literal`` `` style was invisible to it, as was any prefix the code returns that the
  list did not happen to name. An exemption list is what a future contributor adds themselves to,
  and that applies to a detector as much as to a table.

- **`tests/tool_description_baseline.json`, the size gate, and deliberately not a cap.** Length is
  the half that comes back, because markup is visible and length is not. Not a cap, for two
  reasons: an aggregate cap measures a task that never ships, since the table builds all fourteen
  tools where a real task hands the model two to four, and a per-tool cap is a number someone has
  to guess for every tool that does not exist yet, arguable only by editing it upward.

  The gate is whatever the repo ships today, per tool, checked in. Growth past a tolerance (the
  larger of 200 characters and 25%) fails by name and prints both numbers. Making a description
  longer on purpose stays allowed and costs one line in a reviewed diff.
  `RLM_UPDATE_DESCRIPTION_BASELINE=1` regenerates the file, probed for exactly `"1"` rather than
  truthiness so that `=0` means off, applied once per session before any gate reads the file, and
  reported as a per-tool list of what it absorbed: a regeneration that says only "rewritten" turns
  the one loud gate into a silent one. A third test fails when the recorded numbers drift more
  than one allowance above reality, since a baseline above what the code ships cannot catch a
  regression and looks exactly like a passing gate.

## [1.17.0] - 2026-10-14

**The trace wire format is `rlm-harness/trace/v2`.** One key moved: `api_rounds` left the
`run_end.payload.usage` call entries and became its own event. That is the whole migration, a v1
trace still reads, and no public name moves. `ClaudeAgentLM` moves off the dspy interface that 3.5
removes, which is what forced the key. `n` changes meaning too: it now costs one CLI call per
candidate.

### Changed

- **The trace wire format is `rlm-harness/trace/v2`** (`SCHEMA`, in every event envelope). It was
  `v1` from 1.0.0 through 1.16.0. Exactly one thing differs: a `run_end.payload.usage` call entry
  no longer carries an `api_rounds` key, which is now its own event. Nothing else was removed,
  renamed or re-typed.

  **What to do:** nothing, unless you read that key or compare the version string. If you read the
  key, take the last `api_rounds` event instead; its payload keeps the same `rounds` nesting, so
  the parse is unchanged. If you compare the string, accept both. The kit writes `schema` and reads
  it back nowhere, so every v1 trace you already have still loads through `load_events` and every
  exporter, which a test now pins so a later "let us validate the version" cannot strand a corpus.
  `run_start.payload.rlm_harness` remains the field that says which kit wrote a file.

  **Why a bump for one optional sub-field.** Because the rule says so, and the alternative was
  taking the removal quietly inside v1 on the argument that a bump would break every reader of
  every event. That argument was never measured. It is false here: no consumer validates the
  version string (audited across every consumer checkout; the only `schema ==` comparison
  downstream is one consumer checking its own unrelated prefix), and `docs/CONVENTIONS.md` already
  settled that a trace break is a `v2` migration and not a SemVer major on its own, which is why
  this ships in a minor release.
- **`ClaudeAgentLM` is an engine now, not a `forward()`/`aforward()` subclass.** dspy 3.4
  deprecates implementing a custom LM that way and schedules removal for 3.5, in its own words:
  "Implement an engine with `complete(Request) -> Response` and pass it to `dspy.LM(engine=...)`
  instead." The class is a `dspy.LM` holding a sync and an async engine over the same SDK call. The
  suite now runs clean under `-W error::DeprecationWarning`, checked against a positive control (a
  `forward()`-style LM under the same flag still raises), because a flag that silently does nothing
  would make that pass meaningless.

  Two consequences, each with its own pin. An engine-backed LM is **managed**, so dspy would
  consult a cache for it where an unmanaged one's `cache=True` was inert; the constructor now
  defaults `cache=False` so a subscription call keeps touching none, since an injected LM keeps its
  own flag and the kit's default could not reach it. And `copy_lm`'s `rollout_id` variant must keep
  its engine, or the copy would call litellm: that replaces the pin which used to assert the
  ABSENCE of `_engine_spec`.

  `intercept_sub_lm` needed no migration. It overrides `__call__`, not `forward`, and raises no
  deprecation under that flag: the earlier reading of it as a second legacy implementation was
  wrong.
- **`api_rounds` is its own trace event** (`EVENT_API_ROUNDS`, new in `__all__`), recorded live,
  with the payload `{"model": ..., "rounds": [...]}`. It was a key on a `run_end.payload.usage`
  call entry until 1.16.0. The move was forced: an engine-backed LM's usage reaches dspy's tracker
  through `usage_dict`, which rebuilds a fixed key set off the typed `lm15.Usage` and passes
  nothing else through, so the breakdown could not ride along any more (measured both ways on dspy
  3.4.1: present on the legacy path, absent on the engine path). Putting it back beside the right
  entry afterwards was not available either, because a tracker entry carries no per-call identity:
  only position could match it, and position is unsound once dspy owns retries and
  `llm_query_batched` fans calls across threads.

  As its own event it needs no correlation, and `step_id` answers the question the field exists for
  on its own: take the last one. The `rounds` nesting is kept, so a reader that already parsed
  `api_rounds["rounds"]` parses the payload unchanged. One hazard disappears with the move: the
  breakdown no longer passes through `dspy.track_usage()`'s aggregator, which used to merge every
  call's rounds into one flat list with the per-call boundaries lost.

  **Only the new event is additive. The old key's removal is not**, and this entry first called
  the whole change additive, which is how a contract break nearly shipped as a footnote. The key
  arrived in 1.11.0 as an announced field the kit set itself, so the additive-only rule covered it,
  and a removal under that rule is a version bump with a migration rather than a quiet
  disappearance. Hence `trace/v2`, below.

  One caveat comes with the new location: the event is recorded mid-call, so its `step_id` precedes
  the `main_step` or `sub_call` for that same call rather than following it. Taking the last
  breakdown is unaffected, which is the question the field answers. Correlation by adjacency is
  not available, and a reader that tries it gets no error.
- **"Absent usage is not zero" is kept by a different construction.** `lm15.Response.usage` is a
  required field, so omitting the attribute is no longer available: absence is an all-`None`
  `lm15.Usage`, which `usage_dict` reduces to `{}` before the tracker sees it. Both arms are pinned
  now, since a construction that reported absence for everything would have satisfied the old test:
  an unreported usage records nothing, and a genuine zero-token call still records zeroes.
- **The SDK's own cost figure rides in `provider_data`.** dspy reads a cost off
  `_hidden_params["response_cost"]`, which only a litellm response carries, so the number no longer
  reaches `CallResult.cost`. It stays on the response, which is all its previous home amounted to.
- `docs/INVARIANTS.md`'s `ClaudeAgentLM` entry was written as an exemption dated by the
  DeprecationWarning dspy emitted for it. The exemption is resolved rather than renewed, and the
  entry now says what the engine shape owes instead.
- **A connection kwarg on the constructor now raises instead of being ignored.** `dspy.LM` refuses
  `api_key`, `api_base`, `base_url`, `timeout`, `headers` and its other client keys when the LM
  carries a custom engine, because they configure a connection dspy no longer owns. Sampling
  kwargs (`temperature`, `max_tokens`) are still tolerated and still ignored. A construction that
  used to succeed and do nothing now fails loudly, which is the right direction for keys that
  could only have been a mistake on an LM that talks to a local CLI; use `timeout_s=` for the call
  deadline.
- **`n` is a CLI-spawn multiplier now, where it used to be ignored.** dspy's `execute` runs one
  engine call per candidate once the request is canonical (`count = call.n`); an unmanaged LM took
  its hardcoded `n=1` branch instead and the kwarg reached `forward()` only to be dropped.
  Measured across the migration: `n=3` was ONE SDK spawn on 1.16.0 and is three here. So a
  consumer who carried `n=2` over from a litellm config, on the belief this adapter ignores
  sampling kwargs, doubles their subscription calls on upgrade. The constructor warns above 1 and
  names the cost. It does not refuse: asking for k candidates and getting k is dspy's contract,
  so the warning is there for the `n` nobody meant to ask for. `temperature`, `top_p` and
  `max_tokens` are still tolerated and still ignored; the two docstrings that said the same of
  `n` were wrong.
- Three vestigial attributes are gone from the LM (`_alias`, `_timeout_s`, `_cwd`). The values the
  call uses live on its `_ClaudeAgentCall`, nothing in the kit read the copies, and a mutation
  showed two tests were pinning them: changing what the CALL used left the suite green while the
  deadline test went on asserting a copy. The deadline is now driven against a hanging SDK.

### Fixed

- **Structured output reaches the SDK again.** The engine migration above broke it on its way in
  and an independent review caught it before release. `_translate_response_format` read only a
  pydantic model CLASS, which is what the kit's `_LenientJSONAdapter` injects, but on the engine
  path dspy canonicalises that into a dict (`type`, `name`, `strict`, `schema`) before the engine
  sees it, because `lm15.Config.response_format` only accepts a JSON object. So every structured call silently got `output_format=None` and `max_turns=1`, which also
  made the SDK's own validation round unreachable. The dict is now read and re-emitted as the two
  keys the SDK's `output_format` took before; `name`/`strict` are dspy's own and were never sent.
  It survived because nothing in the suite mentioned `output_format`: the `response_format` knob
  on the new test helper existed for exactly this test and went unused until it did. The canonical
  shape is now derived from the installed dspy in `tests/test_dspy_compat.py` instead of from a
  literal, so a repeat goes red there, next to the dspy fact, rather than in a consumer's
  structured output.

- **A planner-seat timeout names itself.** The async engine let `asyncio.wait_for`'s own
  `TimeoutError` through, and that one carries no text, so a hung CLI on the planner seat arrived
  naming neither the adapter nor the number while the sub-LM seat named both. Both seats raise the
  same message now.

### Added

- **What the adapter passes the SDK is pinned now.** `tools=[]` and `setting_sources=[]` are the
  pure-completion guarantee the module docstring and `docs/INVARIANTS.md` both rest on, and no
  test asserted either value: mutating them to a real toolset and to the user's own settings left
  the whole suite green. Measured, then fixed. The same gap hid `max_turns`, the CLI's retry cap,
  the system prompt and `cwd`. All eight options the adapter passes are asserted now, the system
  prompt included: dropping the task's own instructions from every planner request left the whole
  suite green too, which is the one of the eight a live run would have been slowest to show.
- **A test is the instrument for "the kit's LMs are off the interface dspy removes in 3.5"**, with
  its control inside it: a `forward()`-style subclass is driven first and must raise, then the
  kit's own LMs must not. `docs/INVARIANTS.md` claimed a control that lived only in a scratch file,
  and nothing in CI passed `-W error::DeprecationWarning`, so a future edit reintroducing
  `forward()` would have been green. **Both directions are driven**, because dspy decides "legacy"
  per direction (`method = "aforward" if asynchronous else "forward"`): a sync-only version of this
  test left `aforward` free to come back with the suite green and dspy warning, guarding the
  sub-LM seat and missing the planner seat.
- Tests for the paths the migration left uncovered: the async engine (the planner's primary route,
  entirely new surface), that it does not block the loop it was awaited on and that its deadline
  fires there too, the SDK's structured ANSWER (the return half of the fix below, which the test
  fixture had hardcoded to `None`), the rate-limit rung and its negative arm, a non-text part
  being refused, and a recorder that raises mid-call. Each pin is mutation-verified: it goes red
  when the behaviour it names changes, which is not true of a test merely because it passes.
- `EVENT_API_ROUNDS` joins `tests/test_contract.py`'s `must_export` set. The assertion there is a
  SUBSET check, so a new `__all__` entry passes on its own and only membership in `must_export`
  makes a later removal go red: the new constant was exported but unguarded, and deleting it from
  `__all__` left the suite green.
- **The politeness ladder's new dependency is written down and pinned.** dspy computes
  `retries = lm.num_retries if call.managed else 0`, and `managed` flipped from False to True with
  the migration, so dspy's budget (default 3) is live where it used to be structurally zero. What
  keeps a personal subscription from paying four CLI spawns per failed call is only that the
  adapter's errors surface as `LMUnexpectedError`, which dspy does not list as retryable: upstream's
  table, not a kit choice. Measured, pinned with its control, and recorded in `docs/INVARIANTS.md`
  with what to do if it ever goes red (cap `num_retries`, do not relax the assertion).
- **The guide documents dspy's own subscription providers**, which need no kit code:
  `configure()` takes a pre-built LM verbatim, so `dspy.LM("claude-code:sonnet", engine=LM15Engine(),
  async_engine=AsyncLM15Engine())` goes in through the same seam as any other. The model string
  takes `provider:model` with a colon; a slash is read as a litellm prefix and refused. All three of
  `claude-code:`, `openai-codex:` and `xai:` construct and route from here, and the kit's
  `applied_lm_budget` / `lm_cache_is_live` / `copy_lm` all work on the result.

  **`claude-code:` does not work on macOS with a Keychain login**, and the section says so: lm15
  reads the credential only from `~/.claude/.credentials.json` and has no Keychain path, while
  Claude Code on macOS stores it in the Keychain and writes that file only when the Keychain refuses.
  `ClaudeAgentLM` is the macOS path, because the CLI reads the Keychain itself. `openai-codex:` and
  `xai:` read files instead, so they are expected to work where `claude-code:` does not; that
  expectation is not verified from this repo and the settling command is written beside it.

## [1.16.0] - 2026-10-14

dspy 3.4.1 support, and the cap goes back to `<3.5.0`. One new public config field
(`RLMConfig.sandbox_sub_agents`), so a minor bump; `trace/v1` is unchanged.

### Fixed

- **A `ScriptedInterpreter` script is no longer one step short on dspy 3.4.1.** From 3.4.1 `RLM`
  runs one extra `interpreter.execute` before the turn loop, installing a `dspy` shim in the
  sandbox. That consumed step 0 of every script, so a one-step script never reached its SUBMIT, the
  scripted LM ran out of turns, and the symptom surfaced two frames away as `AdapterParseError:
  Expected to find output fields [reasoning, code]`. dspy's own setup executions now consume no step
  and stay out of `.calls`, which consumers read as the model's turns; they are counted in the new
  `ScriptedInterpreter.facade_installs` instead. Two kit tests failed this way, and
  `rlm_harness.testing` is a published seam, so every consumer's offline suite would have failed
  the same way on the day it resolved 3.4.1.
- **A turn-timeout restart no longer silently strips the sandbox `dspy` shim.** The restart spawns a
  fresh Deno that re-mounts files and re-registers tools, but the shim was an `execute`, not a tool
  registration, so dspy never ran it again while the action prompt still told the model it may
  `import dspy`. Measured before the fix: `import dspy` in model code failed after a restart, and
  the model spent its remaining turns on a capability the runtime had silently lost. The kit now
  replays the exact install dspy ran, without naming the shim's source or its host token: both are
  private to dspy.
- **`sanitize_tool_name` / `unique_tool_names` / `assert_repl_safe` no longer pass a tool name dspy
  will refuse.** dspy 3.4.1 reserves `dspy` and every `_dspy`/`__dspy` prefix for its sandbox
  facade, and states that half of the rule as a predicate rather than as members of the attribute
  the kit unioned, so a union of sets under-rejected. Measured on 3.4.1: `sanitize_tool_name("dspy")`
  returned `"dspy"` unchanged and `RLM(...)` then raised `ValueError: Tool name 'dspy' conflicts
  with built-in sandbox function`, which aborts registration for every tool on the task. `SUBMIT`
  was renamed correctly throughout, so the machinery was intact and only the rule was incomplete.
  Signature input fields are checked the same way, because dspy applies the same predicate to both.

### Added

- **`RLMConfig.sandbox_sub_agents`** (`RLM_SANDBOX_SUB_AGENTS`, default on). On, model code may
  `import dspy` and build `Predict` / `ChainOfThought` / `ReAct` / `ReActV2` / `CodeAct` /
  `ProgramOfThought` / `RLM` sub-agents. They run on the HOST, call the run's `sub_lm`, charge
  `max_llm_calls`, and may be handed the task's own tools by name, never one that was not injected.
  The default is on because that is what the installed dspy does. Off refuses the shim install
  through dspy's own degradation path, so dspy drops its two host tools, logs that sub-agents are
  unavailable, and leaves the sub-agent paragraph out of the prompt: the model is never offered a
  capability it does not have. It has no effect on an interpreter supplied via
  `RLMTask(interpreter=...)`, which bypasses `build_interpreter`.
- Worth knowing before leaving it on: a nested `dspy.RLM` built this way records as ONE `sub_call`
  carrying only its final answer. Measured: no `main_step` for the inner turns, no child run id. The
  inner trajectory is not in the trace at all. When a child's trajectory is the point,
  `make_harness_tool` is the seam that keeps it, since the child owns its own rollout and the parent
  records a pointer to it.

### Changed

- **dspy's cap returns to `dspy>=3.4.0,<3.5.0`**, the bound 1.14.0 set, now that both conditions
  1.15.2's cap comment named are met and pinned by tests that go red without the fix. A cap
  tightened to a patch left `dspy-latest.yml` permanently red, and a permanently red detector is a
  deleted detector.
- **`docs/VERIFY.md` no longer says a red `newest deps` means the kit is broken for every fresh
  install.** That was written when dspy was uncapped. With a cap declared, a fresh install resolves a
  dspy the kit is tested on, so a red says something else and still urgent: a dspy exists that the
  kit does not support yet. That is the floor-bump signal, and never a flake. The page also records
  what to do when a red cannot be fixed in the release it appears in: tighten the cap AND write what
  would lift it, so a later reader can tell a held position from a forgotten one.
- **The guide's "depth stays 1 because depth>1 is unsupported upstream" is replaced.** Since 3.4.1
  model code can reach a nested RLM, so the reason is now the measured trace property above rather
  than an upstream gap.

## [1.15.2] - 2026-10-13

Two ways a pyodide/deno sandbox died for good when the model could have recovered, and a tighter
dspy cap. No public name moves; `trace/v1` is unchanged.

### Fixed

- **A cell whose exception carries a value JSON cannot encode no longer kills the sandbox.**
  `d[:500]` on a dict raises `KeyError(slice(None, 500, None))`, and dspy's `runner.js` reports a
  failed cell with a plain `json.dumps` of the exception's args. That raise happened while the
  error was being reported, so Deno exited and the run ended with
  `Deno exited (code 0) ... Unhandled async error: PythonError` instead of handing the model an
  ordinary error to fix. The same happened for a `UnicodeDecodeError` (its args hold bytes), a
  `bytes` or `frozenset` key, a `nan` or `inf` argument, a circular reference, and a `SUBMIT`
  payload holding a `set`. A failed cell now comes back as the usual `CodeExecutionError`, with the
  value shown as its `repr`, and the session keeps its state. A `SUBMIT` that cannot be serialized
  is refused instead of stringified, so a `set` is never accepted as the text `'{1, 2}'`: the model
  gets a recoverable error and submits again.
  Ordinary errors read exactly as before. The kit runs a copy of dspy's `runner.js` with that one
  helper replaced, and stops using the copy by itself once a dspy release fixes it upstream.
- **A turn timeout (`RLM_SANDBOX_TURN_TIMEOUT`) now restarts the sandbox as its message says.**
  It reported "the interpreter was killed and will restart with FRESH state on the next call", but
  dspy marks a session ended once its Deno dies, so the next cell got `PythonInterpreter session
  has ended` and the run failed one turn later. The next cell now runs in a new sandbox with tools
  registered again. Variables from before the timeout are gone, as the message already said.

### Changed

- **dspy is capped below 3.4.1 (`dspy>=3.4.0,<3.4.1`).** dspy 3.4.1 is a patch release that
  changes what a run does: every RLM prompt gains a paragraph about building sub-agents,
  sub-agent calls count against `max_llm_calls`, and one extra setup step runs in the sandbox
  before the first turn. That step shifts every `ScriptedInterpreter` script by one, so scripted
  tests written against 3.4.0 fail on 3.4.1. A fresh install now resolves 3.4.0, and the cap goes
  back to `<3.5.0` in the release that supports 3.4.1.

Nothing to change on your side. If your lock already holds dspy 3.4.1, upgrading moves it back
to 3.4.0. Both fixes apply to every `pyodide`/`deno` run after upgrading.

## [1.15.1] - 2026-09-30

One corrected value in the trace field 1.15.0 added. No public name moves; `trace/v1` gains and loses
no key.

### Fixed

- **`run_end.payload.dspy_settings.cache` reported a LIVE cache for the one LM that cannot have
  one.** It was read off `lm.cache`, and `ClaudeAgentLM` inherits `cache=True` from `dspy.BaseLM`
  while carrying no `_engine_spec`, so dspy treats it as unmanaged and never consults the cache at
  all. A subscription run therefore recorded `cache: {"sub": true}` for a role that structurally
  could not be served from cache. **1.15.0's own entry states that mechanism and its reader ignored
  it.**

  The gate now lives in `_dspy_compat.lm_cache_is_live`, where every dspy fact belongs, rather than
  at the call site. **Its answer is asymmetric and callers must treat it that way**: `False` is
  definitive, since an unmanaged LM or one with `cache=False` cannot be served from cache, while
  `True` means "not ruled out", because dspy narrows `managed` twice more on whether
  `forward`/`aforward` is overridden and reproducing that derivation here would be a second copy of
  upstream logic.

  **A corpus spanning this release holds two meanings for that field on a subscription run**, and
  `run_start.rlm_harness` is what separates them. Nothing else moves: the `disable_history` value,
  the per-role shape, and every other payload key are unchanged.

## [1.15.0] - 2026-09-30

Two dspy defaults `configure()` now turns off, promoted from a downstream consumer. Two new
`RLMConfig` fields and one optional `trace/v1` payload field, all additive.

### Added

- **`RLMConfig.disable_history` (`RLM_DISABLE_HISTORY`, default on) and `RLMConfig.lm_cache`
  (`RLM_LM_CACHE`, default off).** Both are properties of the RLM workload rather than of one
  consumer, which is why they belong here: a whole corpus as the input, retries that re-send
  identical inputs, and a process that outlives many runs.

  **History.** dspy's `record_history` appends every call's full entry, messages and response and
  outputs, to `GLOBAL_HISTORY` and `lm.history` up to `MAX_HISTORY_SIZE = 10_000`, and in an RLM each
  entry holds a whole turn's prompt plus a reasoning-model reply. A consumer running one repository's
  tasks in a SINGLE process recorded 2,413 calls carrying 121.4M prompt and 12.6M completion tokens,
  with the container's cgroup reporting `oom_kill 2` and the process dying 17s into run 81. The
  retained size is estimated from those token counts, since a dead process cannot be measured after
  the fact; the mechanism does not depend on the estimate. The kit never READS that history, and
  turning it off leaves `run_end.payload` carrying identical keys, because usage comes from dspy's
  separate tracker.

  **Cache.** `dspy.LM` defaults `cache=True`, and **every recovery an RLM consumer has is a retry
  with identical inputs**, so a live cache turns each one into a replay of the failure it exists to
  escape. Two consumers hit this independently, each after a "fresh attempt" finished in seconds
  having made no model call. Two independent discoveries is this project's trigger for owning
  something rather than leaving it in each consumer.

- **`run_end.payload.dspy_settings`**: `{"disable_history": bool, "cache": {"main": bool,
  "sub": bool}}`, read off `dspy.settings` and off the LMs rather than echoed from config, for the
  same reason `budgets` is read off the LM. Its own key rather than a field on `budgets`, because
  `budgets` means generation CAPS and overloading it would repeat what 1.12.0 refused for
  `budgets.thinking`. Additive within trace/v1.

### Changed

- **`configure()` now sets a dspy GLOBAL, which is a process-wide side effect and not only a kit
  one.** A consumer that calls `configure()` and then reaches for `dspy.inspect_history()` gets
  nothing back until it sets `RLM_DISABLE_HISTORY=0`; an optimizer's sampling reads the same history.
  The setting rides the existing owner-locked `dspy.configure` call, so on the path where another
  thread configured dspy first it is not applied, for the same reason the LM and adapter are not.
- **An injected `main_lm`/`sub_lm` keeps its own `cache`.** The per-LM flag reaches only the LMs
  `configure()` builds, which is the injected-LM invariant rather than an oversight, so pass
  `dspy.LM(…, cache=False)` yourself if you build one. `RLM_MAIN_LM_KWARGS='{"cache": true}'` still
  wins for one role, because `cache` sits in the shared kwargs before the per-role merge and is
  deliberately not in `_LM_KWARGS_REFUSED`: unlike the five keys in there, it is readable back off
  the LM and therefore visible in the trace.

### Not done, deliberately

- **`dspy.configure_cache(enable_disk_cache=False, enable_memory_cache=False)`**, which is what the
  consumer asked for and runs locally. On dspy 3.4.0 the per-LM flag GATES access to the global
  store, so either one prevents the replay and the per-LM flag is the narrower change. Measured on
  the real objects: a plain `dspy.LM` has `_engine_spec=True` and resolves `use_cache=True`, while
  `ClaudeAgentLM` has `_engine_spec=False` and resolves `use_cache=False`, so the one injected LM
  that mattered never consulted the cache at all.

  **One upstream detail to re-check rather than trust when the dspy version moves.**
  `clients/execution.py`'s `prepare` assigns `managed` three times, and the second is a plain
  overwrite that does not reference the previous value. Read alone it looks able to make an LM with
  no `_engine_spec` managed. It cannot, because it sits inside `if managed and not direct:` and can
  only narrow, so the enclosing guard is the part that decides.

## [1.14.1] - 2026-09-29

Three small correctness fixes and a large documentation audit. No public name moves, `trace/v1` is
untouched, and `RLMTask`'s declaration fields are unchanged, so this is a drop-in upgrade.

**Its real content is what an independent review of everything since 1.14.0 turned up**, over ten
rounds and nineteen findings. Two were code defects, one of them introduced by this range's own
first fix. The rest were claims: about this repo, about the stdlib, and about dspy and its
dependencies, each correct when written and each false by the time someone ran it. The six rules
those failures earned are recorded below, and they are the part worth keeping.

### Fixed

- **`RLMTaskError`'s message carried none of the cause.** Two user reports resolved to one line. A
  missing Deno and a `claude-agent-sdk` CLI failing under a different uid both arrive at `_retry.py`'s
  wrap site as an exception that already says what to do: dspy names `pip install "dspy[deno]"`, and the
  SDK's `ProcessError` folds in the CLI's exit code and stderr. Wrapping replaced both with a sentence
  naming only the output field. `__cause__` and `run_end.payload.error_chain` still carried it, but
  neither is what a consumer sees when its CLI catches `RLMTaskError` and prints `str(e)`, which is how
  an environment problem with a one-line fix reads as the harness going in circles. The cause now goes
  through the existing public `short_error`, so this path cannot flood a terminal either.
- **`atomic_write_text` translated newlines on Windows, and leaked `mkstemp`'s descriptor when
  a bad `encoding` substituted a bookkeeping error for the caller's own.** Without `newline=""` the
  text layer rewrites every `\n` as `\r\n` on Windows, so a tool whose contract is "write this
  content" did not, and `atomic_write_stream`, its sibling in the same module, opens `"wb"` and
  therefore disagreed with it on the same platform. A no-op on POSIX, which is why it survived; pinned on BYTES, since a
  text read-back translates the bug away and passes either way.

  The second half is a fix for this release's own first attempt at it. `os.fdopen` takes ownership of
  `mkstemp`'s descriptor only once it succeeds, so an `except BaseException: os.close(fd)` looked like
  the obvious repair. **CPython's `io.open` already closes the fd on most failure paths**, so that
  close was a DOUBLE close raising `OSError: [Errno 9]` over the real error and demoting it to
  `__context__`, and in a process with other threads it could close a descriptor one of them had since
  been handed at the same number. Reachable from the public surface, since `make_write_file_tool` and
  `make_edit_file_tool` pass a caller's `encoding` straight through. `codecs.lookup(encoding)` before
  `mkstemp` removes the failure instead of handling it: the caller now gets their own `LookupError`,
  with no descriptor and no temp file ever created.

- **`resolve_within_root` RAISED instead of refusing for a path with no shared anchor.**
  `os.path.commonpath` does not answer when two paths share no anchor, it raises, and on Windows
  `ntpath.commonpath(["C:\\root", "D:\\evil"])` is `ValueError: Paths don't have the same drive`.
  `os.path.join` lets an absolute candidate replace the root outright, so a `"D:/evil"` argument
  reaches it. Every caller treats only `None` as the refusal, and `make_write_file_tool` /
  `make_edit_file_tool` promise their tool returns a string "(never raises)" for a path that escapes
  the root, so on Windows the tool raised out of the REPL for an input the guard exists to reject
  calmly. A path on another drive is definitionally outside the root, so it is a refusal now.
  Pre-existing and POSIX-invisible; surfaced by adding the Windows axis rather than by running it.

### Added

- **`ci.yml` gains a `test-windows` job.** `pyproject.toml` has declared
  `Operating System :: OS Independent` since 1.0.0 and nothing checked it: every other job here is
  `ubuntu-latest` bar `install-check.yml`'s macOS leg, so the third platform the classifier promises had
  no reader. One interpreter, because a Windows break is OS-shaped rather than version-shaped.

  **Its first run answered the question it was added to ask: 12 failures, 1045 passes, and every failure
  was a POSIX assumption in a TEST rather than a defect in the library.** Mode bits do not exist on
  Windows, `os.kill(pid, 0)` is not an existence probe there, a backslash is a path separator so a
  "literal `pkg\util.py`" check contradicts its own neighbour, `terminate()` maps to an uncatchable
  `TerminateProcess`, and a daemon that answers `docker info` can still refuse every Linux image. All
  twelve are platform-aware now, and `rlm-harness[mcp]` works there: the stdio child spawns and is
  reaped. **A green still does not mean a live run works on Windows**: Deno starts lazily on the
  sandbox's first turn and no job in this repo starts one, so the WASM sandbox is unproven on every
  platform, and `pip install "dspy[deno]"` resolves a `win_amd64` wheel and no `win_arm64` one.

### Changed

- **`CLAUDE.md` is gone; the agent guide is `AGENTS.md`, and its rules moved into `docs/`.** Claude Code
  reads `AGENTS.md` natively, so a Claude-specific filename costs cross-agent portability and buys
  nothing. The split is the substance: 532 lines loaded on every request, about 13k tokens whether or not
  any of it applied, became a root that holds only what is true for every task, plus the trigger for
  each of [`docs/INVARIANTS.md`](docs/INVARIANTS.md) (the invariants),
  [`docs/VERIFY.md`](docs/VERIFY.md) (the CI axes and what each cannot see),
  [`docs/CONVENTIONS.md`](docs/CONVENTIONS.md) (versioning and the consumer loop) and
  [`docs/HANDOFF.md`](docs/HANDOFF.md), which was `.claude/rules/handoff.md` and which Claude Code
  auto-loaded. **No line count is quoted for the root on purpose**: the first draft of this entry said
  63, the review round after it made the file 66, and the round that fixed THAT made it 73, while this
  same entry records the change that grew it. A self-reported size is a claim the next edit falsifies.

  **What moved is the CONTENT; every TRIGGER stayed resident**, because progressive disclosure fails on
  a tripwire: an agent that has not read a rule does not know the rule applies. So the root names the
  moment for each document rather than describing it.

  A split creates one defect class that nothing in the diff looks like: a cross-reference that was true
  while one file held both ends. An independent review found four, including the one place the first
  pass repointed by pattern instead of by target. **The sweep a split needs is direction words and
  partial names, not the moved filename.** Two deliberate non-edits: the `CLAUDE.md` in
  `claude_agent_lm.py`'s `setting_sources=[]` comment means the END USER's own file, and this file's own
  mentions record a file that had that name at the time.
- **This file is no longer a running account.** Every release entry in it was rewritten to
  carry the settled facts, the measurements, and the one reason that makes each non-obvious, and to drop
  investigation narration, process steps and design deliberation, roughly halving it from the 3,174
  lines it held at `f1595ac`. The durable rules those entries used to re-teach live in
  `docs/INVARIANTS.md`, which is where a reader is sent instead.

  **An independent review then found the first pass had overclaimed itself.** It said "no claim and no
  number removed", and that was false on nine counts: a dangling reference where 1.2.1 cites what
  "1.2.0 left open" after the referent was deleted, two consumer-actionable warnings (that the pre-1.6.0
  corpus cannot be split by kit version at all, and that neither 1.5.0 floor breaks a consumer because
  nothing pins dspy or mcp directly), two verification runs, and the per-release version matrices that
  recorded which dspy, Python and mcp versions each release was actually verified against. All are
  restored in the entries they belong to. **A subtractive rewrite cannot audit itself**: the same pass that decides a sentence
  is narration is the one that would have to notice another entry quotes it, and it reads both with the
  same eye. Two of the three greps used to check this file also gave confident wrong answers, because
  re-wrapping moves a quoted phrase across a line boundary: check it whitespace-insensitively, and read
  cross-references per entry rather than by pattern.

  **Two more rules came out of the rounds that followed, and both are about writing rather than
  cutting.** A document must not assert a fact about ITSELF unless a test pins it: a line count, an
  entry count, an invariant count, a job count. Each of those was correct when written and wrong within
  a round, because the commit that states such a number is usually the one that changes it, and a
  reader cannot tell a stale one from a live one. `tests/test_contract.py` is the other exit where a
  count is genuinely load-bearing. **But a test MENTIONING the number is not a pin: it has to go RED
  when the count moves.** `test_event_type_strings_are_frozen` names all seven `EVENT_*` constants and
  asserts their values, which catches a rename and catches nothing about an eighth arriving, measured:
  adding `EVENT_FOO` to `trace.py` passed the entire suite. So "seven" was quoted in three documents on
  the strength of a test that did not pin it, inside the very rule written to stop that. There is a real
  pin now, `test_the_event_type_SET_is_closed`, in the strict shape `RUN_FACT_KEYS` already used, and it
  goes red on an eighth. Adding an event type stays legal under additive-only-within-v1; the visible
  diff to a contract test is the point, since every downstream reader has to learn the new type.

  **And the discriminator for which exit to take, which is the part that stops the mechanism being
  applied past the reason it worked: pin a count when drift imposes cost on someone OUTSIDE this
  repo, drop it when drift only makes a sentence wrong.** That is why the `EVENT_*` set is pinned and
  the CI job roster is not. An eighth event type is work every consumer reading `trace/v1` has to do.
  A ninth CI job costs nobody anything, so a YAML-parsing test would charge the same price and buy
  only doc accuracy, going red on a legitimate addition whose correct fix is to edit the test.
  `docs/VERIFY.md` states the two PROPERTIES that bullet actually rested on instead, since a property
  survives someone adding a job and a roster cannot. And RESTORING a dropped measurement is exactly as capable of inventing one as cutting
  was of losing it: this entry's own restoration pass wrote "verified on both dspy 3.2.1 and 3.3.0"
  into 1.2.0, a release whose headline is that 3.2.x no longer installs. Diff a restoration against the
  original text, never against memory of it.

  **And the rule the eight rounds actually earned, which is not "be more careful".** The asymmetry
  driving them: a FINDING is verified against reality, while a FIX is verified against the finding,
  so a fix inherits the finding's evidence and then writes new explanatory prose that carries none.
  More care lowers the per-sentence error rate; it does not change that ratio. The regularity in this
  range's own record is sharper than the argument: **every subtractive fix held, and every fix that
  replaced one explanation with another needed a follow-up.** Held with no follow-up ever: the root's
  line count, the `(4300)` quote, "the 24 invariants", "ten jobs across four workflows", "all 28
  releases", the CI job roster, `task.py`'s "four fields", and "the matrix midpoint". Needed one: the
  Deno bound (two more sites found later), the `is_dir` story (three files fixed, `ci.yml` missed),
  the litellm ownership (four more sites), and the restoration pass that invented a dspy 3.2.1
  verification. So **prefer the fix that deletes a claim to the fix that replaces it**: a deleted
  claim cannot go stale or be miscited, while a replacement is a fresh liability with the same failure
  modes as the one it replaced. The question before writing a replacement is not "is this true?" but
  **"will I find out when this stops being true?"** If no, delete it, or attach the command that
  settles it, which is what the third tier below does from the other side.

  **The general form of all of this is now a bullet in `docs/VERIFY.md`, beside the Deno bound it
  came from**, with a resident trigger in `AGENTS.md` because the moment it applies is writing a
  sentence. A claim about the world outside this repo is one of two kinds. An EXECUTABLE one, naming
  a version, symbol, path or behaviour of an installed package, is auditable forever, so it will
  eventually be checked and must be re-measured before being requoted. A CORPUS-ATTRIBUTED one
  ("385 runs", "141 traces") is auditable exactly ONCE, at the moment it is written, because no
  review of this repo can reach the corpus; its only control is quoting the corpus size and the
  moment, which "Before believing a count" already demanded. Naming the second half is what stops
  the rule being read as "sweep everything", when half of it can never be swept.
- **The README leads with the portable Deno install.** `brew install deno` was first and
  `pip install "dspy[deno]"` was the alternative, so a Windows or Linux reader met a package manager
  they may not have before the path that works everywhere. It also now states what makes a missing Deno
  confusing rather than merely inconvenient: it starts LAZILY on the sandbox's first turn, so it fails
  at neither import nor `configure()`.

### Documented

- **Four invariants described mechanisms that dspy 3.4.0 changed, while the rules they carry still
  bind.** Corrected because a reader who checks a stated mechanism, finds it false, and concludes the
  rule is obsolete is the failure mode a stale justification actually causes. An `async def` tool no
  longer hands the model an un-awaited `"<coroutine object …>"`: 3.4.0's `invoke_tool` appends
  `_await_in_sync`, which calls `run_until_complete` on the loop `RLMTask.arun` is already running,
  so it raises `RuntimeError` instead. Loud rather than silent, and still a broken tool. dspy's
  `llm_query_batched` submits with `contextvars.copy_context().run`, so its workers DO inherit the
  caller's context, which makes `run_isolated`'s bare thread a CONTRAST rather than the analogue the
  note claimed. The untouched-return-on-unrecognised-shape rule lives in `sub_lm.py`, not in the
  shim, which ends `return [text]`. And `export_sft_turns` has no `reward=` parameter at all, which
  is a stronger version of the reward-free property than "every exporter carries the hook", not a gap
  in it.
- **`AGENTS.md` under-counted the CI axes and left two invariants without a resident trigger.** The
  root now points at `docs/VERIFY.md` for the job list instead of counting them. The two measurement
  invariants fire when you are READING a
  corpus rather than editing a file, so "before editing anything under `rlm_harness/`" never reaches
  them; they have their own moment now. The "paste the output" half of the verify rule moved into the
  root too, since it applies to every done claim rather than only to a stdlib or platform change.

### Fixed (claims about the outside world, found by running them)

- **`make_grep_files_tool` told a consumer, in the `ImportError` they actually read, that stdlib `re`
  "cannot be bounded by ANY pure-Python mechanism, including `signal.alarm`". It can.** Measured: a
  `SIGALRM` handler broke out of `re.search(r"(a+)+$", "a"*40+"b")` at 1.04s, mid-match on a pattern
  that otherwise runs for minutes, because CPython's `sre` engine calls `PyErr_CheckSignals()`
  periodically. Requiring `regex` is still right, on grounds the text did not give and which are both
  true and checkable: `signal.alarm` is MAIN-THREAD-only, and this tool runs from a `dspy.RLM` REPL
  and can be dispatched on a `ThreadPoolExecutor` worker; and it is POSIX-only, so Windows has no
  `SIGALRM` at all.
- **The 600s request default and the retry ladder were attributed to litellm, which is not on dspy
  3.4.0's default path.** `select_backend` returns `native=True` for every LM shape this kit builds,
  plain, with `api_base`, and with `timeout`, and `_engine_spec` is `'auto'`, so the vendored `lm15`
  engine handles the call and there is no 600 anywhere in it. The real owner, measured on
  openai 2.41.0, is the provider SDK: `DEFAULT_TIMEOUT` is
  `Timeout(connect=5.0, read=600, write=600, pool=600)` and `DEFAULT_MAX_RETRIES` is 2. litellm's
  `COMPLETION_HTTP_FALLBACK_SECONDS` is genuinely 600.0, and dspy's `num_retries` is genuinely 3.
  **Every figure was right and the ownership was wrong**, which is exactly why "verified by execution,
  not read off the docs" did not catch it: execution verified the NUMBER. Corrected in `config.py`
  and at four places in the guide.
- **`_dspy_compat.py` asserted the seam dspy 3.4.0 deleted, and its own file contradicted it 90 lines
  down.** It said the interpreter seam is "HARDCODED to the `forward()`-positional form" and that a
  dspy moving it back to the constructor would raise from `aforward`. `aforward` is
  `(self, *, interpreter_factory=None, **input_args)`, keyword-only, the kit passes the factory to
  the CONSTRUCTOR, and `task.py` calls `await rlm.aforward(**inputs)` with nothing positional. The
  predicted failure mode was backwards.
- **`ci.yml` cited a stdlib boundary that never existed.** It said `ZipInfo.is_dir()` "moved between
  3.11 and 3.12". Measured: 3.11.0 indexes `filename[-1]`, 3.11.13 does not, so the move was a PATCH
  within 3.11 and the framing was wrong when written rather than stale now. It cites
  `ZipFile.writestr("")` instead, which still raises on 3.11 and returns fine on 3.12+.

  **This one survived the round that fixed its siblings because that round's report named three files
  and nobody swept for the claim.** Exactly the failure this range already recorded against
  `ca29731`, which named three Deno sites and fixed two. A finding without a sibling sweep is half a
  finding, in either direction: the reporter owes the sweep as much as the fixer does.

- **`task.py`'s `custom_types` workaround has a dead premise.** It said dspy "silently drops
  `custom_types` when `instructions is None`". It does not, on 3.4.0: measured, without
  `custom_types` both `None` and `""` raise `ValueError: Unknown name`, and with it both resolve.
  The line stays because it costs nothing; the comment no longer asserts the mechanism.

  **Getting the CONTROL right is the whole experiment, and it took three attempts.** dspy falls back
  to walking the call stack with `sys._getframe`, so a type reachable by NAME from any frame makes
  the control PASS, which proves nothing. Binding it at module level fails that way; so does creating
  it inside the function that calls `dspy.Signature`, because that frame holds the name too. Only a
  type minted in one function and passed to another under a different name is genuinely unreachable.
  A passing control is the signature of this mistake, and the invariant about not relying on
  call-stack resolution is exactly what the failing control demonstrates.
- **`make_extract_archive_tool`'s standing justification named zip as the example it is least true
  of.** "`zipfile.extractall()`/`tarfile.extractall()` are not safe by default: a malicious entry can
  carry an absolute path, a `..`-traversal path" is wrong for zip on every supported version:
  measured, entries `../evil` and `/abs_evil` both land INSIDE the destination, and zipfile never
  creates symlinks. `tarfile` does escape, on 3.11 and 3.13, and stops on 3.14, whose default `data`
  filter raises `OutsideDestinationError`, which is inside dspy's own `>=3.10,<3.15`.

  So the stdlib's behaviour is format-dependent AND version-dependent, which is a better argument
  for owning the check than the one it replaces: this tool refuses by its own containment on every
  format and every version, a promise the stdlib does not make. No security defect: the code always
  did its own `resolve_within_root` containment and is unchanged.

  Worth recording how this was found. The claim also sits in a dated 1.3.0 entry, and the instinct
  was to leave that alone, correctly, since this project's convention is to retract in the CURRENT
  entry rather than edit a historical one. **Sweeping first moved the finding off the historical
  entry and onto two LIVE ones**, which is where it mattered. Two further claims measured wrong in
  the same pass, PyPI's refusal of `rlm-kit` attributed to PEP 503 normalisation when
  `canonicalize_name` leaves the two names distinct, and litellm described as chaining with `from`
  when it chains through `__context__` only, have no live site at all and are left standing as the
  record of what was believed.

- **Two more stdlib claims went stale under the FLOOR rather than above it, which is a different
  failure from the one the docs teach.** `grounding.py` quoted the integer-conversion error as
  `Exceeds the limit (4300)`; measured, that is right on 3.11.0 and reads `(4300 digits)` from
  3.11.13 onward. Together with `ZipInfo.is_dir()`, which indexed `filename[-1]` on 3.11.0 and uses
  `endswith` by 3.11.13, that is two claims written against 3.11.0, invalidated by a 3.11 PATCH, and
  still cited in shipped files as live 3.11-versus-3.12 differences. `docs/VERIFY.md`'s 3.11 bullet
  was framed entirely around "the versions differ" and now names the one that actually happens:
  **re-measure a 3.11 claim against CURRENT 3.11.x, because the axis is the patch level.**
- **"The project's default interpreter (3.12 today)" describes nothing, and a CI decision rested on
  it.** `requires-python` is `>=3.11` with no `.python-version`, so `uv run` takes the newest
  interpreter present: this checkout resolves to **3.14.3**, which the CI matrix (3.11, 3.12, 3.13)
  does not test at all. **So every "N passed" reported from a local run here is qualified by that**,
  and `ci.yml`'s "3.12 because it is the project's default interpreter" was resting a real choice on
  a non-existent fact. It now says the matrix midpoint, which stays true. `AGENTS.md` says to check
  `uv run python -V` before trusting a local pass.
- **The three claims that cannot be checked from here now carry the command that settles each**, per
  the middle tier of the two-kinds-of-claim rule: `@runtime_checkable` in dspy 3.2.1, hatchling
  1.27's own default metadata version, and the absent `win_arm64` `deno` wheel. Writing the command
  beside the claim is what keeps them out of the corpus bucket, where they would be treated as
  permanently on trust while being one command away.
- **Two reported leads were dropped as false positives rather than passed on**, which is worth
  recording because the cost of a false finding is a pointless edit to correct prose: `discover.py`
  already distinguishes pathspec's deprecated `gitwildmatch` FACTORY NAME from the `gitwildmatch`
  SYNTAX the docs name, and every live `UsageTracker` site is already version-scoped, with 3.4.0
  still ADDING same-typed values and only the mixed case becoming first-wins.

### Known, not fixed here

- **The edit tool's READ side still translates newlines** (`tools/edit.py:200` opens without
  `newline=""`). Unlike the write side this is a judgement, not a bug: with translation a model's `\n`
  search string matches a CRLF file but the edit rewrites every line ending in it; without it the file
  is preserved and the search misses.
- **`requires-python` permits 3.14, and nothing else in the project acknowledges it.** Measured:
  `requires-python` is `>=3.11` with no upper bound, the classifiers stop at 3.13, the CI matrix is
  3.11/3.12/3.13, and `import rlm_harness` works on 3.14.3. So a consumer can install on an
  interpreter this project neither declares nor tests, and the only evidence it works is that a local
  venv happened to resolve there during this review. **Recorded rather than decided**, because the
  three exits are a support-policy call and not a defect fix: cap `requires-python` at `<3.14`, or add
  3.14 to the matrix and the classifiers, or leave it open and say in `AGENTS.md` that the floor is
  tested and the ceiling is not.
- **A THIRD flake, observed once and previously unrecorded**:
  `tests/test_mcp.py::test_mcp_catalog_lazy_is_per_transport`, a `TimeoutError`. It spawns a stdio
  MCP subprocess under `McpCatalog(..., timeout=5)`, the tightest budget in that file, and it failed
  in the slowest full-suite run recorded during this work (196.7s against a normal 80-116s) while
  passing 5 of 5 in isolation. **Not reachable from this range's diff**: `rlm_harness/mcp.py` is not
  in it at all, and the only change to `tests/test_mcp.py` is a `_process_is_alive` helper used by a
  different test. Recorded rather than left for the next person to rediscover, because this review
  spent real effort twice on flakes whose written characterisation was wrong, and an unrecorded one
  costs strictly more than a wrongly-described one. One observation is not a rate.
- **Two further pre-existing test flakes, both outside 1.14.0's diff, both worth one issue.**
  `tests/test_isolation.py::test_sigterm_ignoring_factory_escalates_to_sigkill` is not a slow-host
  timing flake: it reproduced 8 times in 10 on a loaded machine against a LOWER-bound assertion
  (`assert 1.5 < elapsed`), observed failing at 1.10s. A fast failure means the child died on
  `terminate()`, so the escalation the test is named for did not fire because the child had not yet
  installed its handler: a child-startup race and the hollow-green direction. Not macOS-specific, since
  `isolation.py` pins the `spawn` context everywhere, so a shared runner is the reproducing condition.
  `_patch_process_capture` assigns `ctx.Process` on the `get_context("spawn")` SINGLETON while
  `monkeypatch` restores only `get_context`, so that override leaks into the rest of the session. The
  fix is to observe the escalation directly rather than through wall-clock, and to restore
  `ctx.Process`. **Record the SIGNATURE, not a rate: every failure lands UNDER the 1.5s bound and
  every pass lands at 2.07s or more.** Measured across 28 isolated runs by two readers: 10 here gave
  9 passes at 2.07-2.53s and one failure at 1.113s; 18 elsewhere gave failures at 1.49-1.65s against
  passes at 2.07-2.73s. Bimodal, not a continuum, which is exactly a race resolving two ways and
  confirms the child-startup cause above. **It is neither load-dependent nor suite-dependent**: one
  batch failed three times with nothing else running and the next passed eight times immediately
  after, and it reproduces with only its own test selected.

  Its recorded "8 times in 10 on a loaded machine" is the third flake characterisation in this file to
  be wrong, and all three were wrong the same way: **a condition fitted to a small sample.** At a
  roughly bimodal 20%, six runs reads as 50% and eight reads as 0%, so "never reproduced for me",
  "8 in 10" and "only under load" are the same event sampled too few times. A signature is checkable
  in ONE run and cannot be wrong the way a rate can. `tests/test_tool_durations.py::test_the_fill_keeps_sub_millisecond_resolution` is the
  mirror shape: a 1 ms UPPER bound over `sum(range(20000))` plus the recording plumbing.

  **It has no reproducing condition. It has a heavy tail, and three attempts to name a trigger were
  all fitting a story to a coin flip.** The recorded reading was "the cold or loaded first run of a
  batch"; it then failed a full-suite run at 96s, an ordinary unloaded time here, so that was replaced
  with "the full-suite CONTEXT"; and that is wrong too. Measured three ways, independently:

  - **The timed work alone exceeds the ceiling unconditionally.** `sum(range(20000))`, sampled 600
    times with nothing else running, gives p50 0.507 ms, **p95 1.437 ms**, p99 3.619 ms, max 18.2 ms,
    and 10.0% of samples at or above the test's 1 ms bound. The assertion's window is wider than that,
    since `record_tool_call`'s plumbing is inside it.
  - **It fails in ISOLATION**, which is what settles it: 1 failure in 20 runs of that test alone on a
    quiet host, and 3 in 25 on a busy one. No suite, no accumulation, no order effect (there is no
    `pytest-randomly` here, so order is deterministic, and a deterministic order cannot produce
    intermittent failure).
  - **A handful of passes is not evidence against it.** At these rates, 8 consecutive passes is about
    a 1-in-3 event and 3 is about 3-in-4. Both were read as pointing at a condition; neither was
    informative. That is the "what would this reader return if everything were working" check in
    `docs/INVARIANTS.md`, failed on a sample of three.

  So a 1 ms ceiling over ~0.5 ms of real work, against a distribution whose p99 is several times its
  median, fires at a rate that is a HOST property rather than a condition anyone can reproduce on
  request. Linux CI has been green on it throughout, so that tail is far tighter. Whether load raises
  the rate (5% quiet against 12% busy) is suggested and not established: small n, two setups.

  **A lead for whoever takes it, not a fix**: the property under test is that the fill is NOT rounded
  to milliseconds, and proving that by timing real work makes it a bet on host speed. The sibling test
  in the same file already proves precision the robust way, passing an explicit `duration_s=0.001` and
  asserting it round-trips at 6 dp. Asserting round-trip rather than magnitude would decouple the
  property from the host entirely.

## [1.14.0] - 2026-09-26

dspy 3.4.0 support. Requires dspy `>=3.4.0,<3.5.0`.

### Changed

- **dspy is now CAPPED, not just floored: `>=3.4.0,<3.5.0`, and pydantic `>=2.11.0`.** The cap
  reverses the no-upper-bound policy this file and `pyproject.toml` used to state, which was tested
  twice and broke a consumer both times (3.3.0's three renames, CHANGELOG 1.0.1; 3.4.0's removal of
  the interpreter seam). `<3.5.0` is upstream's own boundary rather than a guess: several 3.4.0
  deprecations say "removal in 3.5". `uv run --with "dspy==<newer>"` overrides the bound, measured,
  so `dspy-latest.yml` still tests the newest dspy. See `docs/INVARIANTS.md`, "Every dspy API
  difference is resolved in `_dspy_compat.py`".
- **Older releases stay broken on dspy 3.4.0 and the cap cannot reach back.** PyPI metadata cannot be
  amended after upload, so `pip install rlm-harness==1.13.0` still resolves dspy 3.4.0 and still
  fails, as does every earlier version. A consumer pinned to an older kit must pin `dspy<3.4.0`
  alongside it, or upgrade.
- **The interpreter is supplied through `interpreter_factory=`**, the only seam 3.4.0 left. A
  caller-supplied interpreter now goes out through new `sandbox.caller_owned`, a shutdown-suppressing
  view, so `RLMTask(interpreter=…)` keeps meaning what it says. Two consequences: a retry gets a
  FRESH sandbox on the string path, where every attempt used to re-enter the same dirty REPL
  namespace; and `dspy.settings.interpreter_factory`, new in 3.4.0, cannot substitute the runtime
  that executes model code.
- **An interpreter that describes nothing now yields NO "Execution environment:" prompt section**,
  where 1.13.0 gave it dspy's Pyodide text. A prompt change, so it is called out: only a consumer
  with an undescribed custom interpreter sees it. The default `pyodide` path is byte-identical.
- **The typed sub-LM response moved class AND layout**, `dspy.LMResponse` (a list of `.outputs`) to
  `dspy.lm15.Response` (one `.message`), so `_dspy_compat` assumes neither and probes both. `.text`
  now joins parts with `"\n"` instead of `""`.

### Fixed

- **`_InterceptedSubLM.copy()`.** 3.4.0's `dspy.LM.copy` reads `self._engine_spec`, which raised
  through the wrapper for any base that is not itself a `dspy.LM`, including `ClaudeAgentLM`. It also
  repairs something wrong on EVERY version: `copy(rollout_id=1)` updated the wrapper's decorative
  `kwargs` while `_base`, the object that makes the request, never saw it.

### Documented

- **dspy's usage merge changed and the kit did not have to.** 3.3.1 added same-named values blind;
  3.4.0 gates addition and silently keeps the FIRST non-summable value. The kit reads per-call
  entries, so nothing in `run_end.payload.usage` is lost either way.
- **`optimize.compile_task`'s documented blocker is void.** It assumed dspy would invoke the metadata
  carrier that deliberately raised. With a real factory that path works and each pass gets its own
  sandbox.

## [1.13.0] - 2026-09-24

1.12.0 records the budget a run carried in `run_end`. A run killed by a signal never writes one.

### Added

- **`applied_lm_budget` and `applied_thinking_budget` are PUBLIC**, re-exported from `rlm_harness`.
  A consumer calls them after `configure()` and records the result in its own `run_start` meta, which
  is written before the run begins and so survives a run that never reaches `run_end`. An exception
  still writes `run_end` via `TraceRecorder.__exit__`; a signal does not, and a runner enforcing a
  wall-clock timeout with `killpg` is exactly where a thinking runaway lands. A seam rather than a
  field because `run_start` is written before the task exists in that scope and the trace is
  append-only, so the recorder could write only a partial copy. The shapes were already frozen in
  trace/v1, so this adds no new promise.

### Fixed

- **An escalation the PROVIDER refused recorded nothing, so a run that escalated repeatedly read as
  one that never escalated.** `_InterceptedSubLM.__call__` wrote its `sub_call` after the base LM
  returned, so a raise skipped it. Found in production: 8 of 10 runs escalated 2-3 times each, every
  call failed with `no healthy deployments`, all 10 finished anyway, and the traces recorded zero
  escalations. The failed call now records `raw: null`, `processed: null`, the provider's error
  through `short_error`, and `cause: "endpoint"`. The exception propagates unchanged.
- **`sub_call` carries `cause`**, in the same `ok` / `invalid` / `endpoint` vocabulary a `tool_call`
  uses, because `error` alone could not separate a rejected output from a provider that never
  answered. Additive within trace/v1. A successful sub-LM call's usage does reach
  `run_end.payload.usage` keyed by the sub model, including through `llm_query_batched`'s thread
  fan-out, so an absent sub-model key means the planner did not escalate.

### Documented

- **A thinking budget set for one task binds on every task in the process**, since the env var is
  read once per process. Measured on the first production deployment of 1.12.0: 2 of 29 planner calls
  in one task and 6 of 84 in another reasoned past 16384, all finished well under the 32768 cap, and
  every cut call still produced a usable turn. Whether the RESULT is worse is a question an ok rate
  cannot answer, so the guide says to measure the output rather than the completion.

## [1.12.0] - 2026-09-24

A reasoning model whose THINKING runs away does not present as a long answer. It presents as a parse
failure, and nothing in the kit could bound it.

### Added

- **`RLMConfig.main_lm_kwargs` / `sub_lm_kwargs` (`RLM_MAIN_LM_KWARGS` / `RLM_SUB_LM_KWARGS`), a
  per-ROLE passthrough of extra `dspy.LM` kwargs**, merged over what `configure()` builds for that
  role only. Unset puts no new key on the wire. A top-level key is a litellm parameter and gets
  litellm's per-provider mapping; a key under `extra_body` goes RAW into the request body, which is
  what a server-specific name needs.

  Measured on a consumer's vLLM deployment after a model swap: 53% of attempts carried a call at the
  32768 `max_tokens` cap, and inside those the median `reasoning_tokens` was the whole budget with no
  content. One such call kills the attempt with `AdapterParseError`, which reads as a model that
  cannot follow the schema. A `thinking_token_budget` of 16384 gave 0 of 155 calls at the cap, and
  every call cut AT the budget still produced a usable turn.

  **The kit ships the mechanism and no vocabulary of its own.** A named `RLM_THINKING_BUDGET` would
  promise that one word means the same thing everywhere, and that fails inside a single model family:
  `reasoning_effort`, the one name litellm maps across providers, moved reasoning the WRONG way on
  that model (`low` 2443-2562 tokens against 2237 at the default) while breaking the output-format
  instruction in front of a JSON adapter.

  **Keys `configure()` owns are refused at parse time** (`model`, `api_key`, `base_url`,
  `custom_llm_provider`, `timeout`), never silently dropped and never silently winning. The line is
  whether the TRACE can see the override: those five are recorded nowhere. `max_tokens` IS readable
  off the LM, so `RLM_SUB_LM_KWARGS='{"max_tokens":4096}'` is how a per-role generation cap works.

- **`run_end.payload.budgets.thinking`**: `{"main"/"sub": {"value": int, "key": str}}`, where `key`
  is the dotted path the value was found at. Additive within trace/v1. Its own key rather than a
  field on `budgets.main`, whose PRESENCE means "this role carried a token cap".

  **The name table is on the READ path only**, so an unrecognised name still reaches the server and
  is merely not annotated: **absent means NOT RECOGNISED, never "no budget"**. This is also the
  answer to the feature's blind spot, that a passthrough cannot report a key the server ignored;
  pairing `budgets.thinking` with `usage`'s `reasoning_tokens` makes that checkable per run.

- **A warning when a thinking budget is `>=` the role's generation cap**, and another when a
  passthrough lands on a role `configure()` did not build. Both warn and never fail.

### Documented

- **The guide's "Per-role LM request parameters" section carries a measured quoting matrix.** The
  four layers disagree: a shell-sourced file needs the single quotes, `docker run --env-file` never
  strips them, while compose's `env_file` and python-dotenv strip them and accept every form. No
  single spelling survives all four; single-quoted is the right default.
- **Every em-dash is gone from the repo's prose**, docs, docstrings, comments, workflows and hook
  scripts alike. The 30 that sat inside runtime strings changed wording only.

### CI

- **`.githooks/` blocks a commit carrying a private project name, with the denylist kept OUTSIDE the
  repo.** The vendor-neutrality rule held for every file and every published release note and failed
  twice in commit MESSAGES, 128 and 176 commits deep. Enable in a clone with `git config
  core.hooksPath .githooks`; see `docs/VERIFY.md` for why a missing list skips rather than blocks.
- **`release.yml` records three things that only bite at publish time.** A `release: published` event
  runs the workflow at the TAG's commit, so fixing it on `main` does nothing until the tag is
  re-pointed. `requires = ["hatchling>=1.27"]` is a lower bound, so what gets uploaded can change
  with nothing here changing: a consumer's release failed on `InvalidDistribution: '2.5' is not a
  valid metadata version` when hatchling moved to core metadata 2.5 and the twine bundled in
  `gh-action-pypi-publish` below v1.14.2 rejected it. And `pypi.org/pypi/<name>/json` is CDN-cached:
  it reported a stale "latest" while publishing 1.11.0, where `/simple/` and
  `/pypi/<name>/<version>/json` were both correct.

## [1.11.2] - 2026-09-11

A trace is not written in the order it happened, and the RL exporter sorted by the order it was
written. Every `state` it produced was wrong, systematically, in opposite directions per kind.

### Fixed

- **`export_actions` sequenced by `step_id`, which is WRITE order, so every `state` was wrong.**
  `record_main_trajectory` flushes the whole trajectory once `aforward()` has returned, so a turn's
  `step_id` is higher than every live `tool_call`/`sub_call` of the same attempt. Sorting the three
  action types together by it put EVERY turn after EVERY tool call, and `state`, documented as "the
  ordered list of prior actions", came out wrong in one direction per kind: **a tool record's prior
  actions contained no turns at all, and a turn's contained every tool call.** Every record of every
  run that used tools, in every corpus, since the exporter shipped, because no test ever exported a
  MIXED-family run.

  Records now interleave on `ts`, whose documented purpose is placing a turn against the live events
  around it, and a turn's stamp is taken when its reasoning was PARSED, so it correctly precedes the
  tool calls that turn's code then makes. Turns keep `payload["turn"]` order among themselves, since
  an unmatched turn falls back to the flush time; a corpus with no timestamps falls back to
  `step_id`. The record SHAPE is unchanged.

  **A dataset previously exported from a tool-using run is worth re-exporting, with one limit**: it
  recovers nothing for a run whose turn stamps were never matched, because a flush time is later than
  every live event and the merge reproduces the old order exactly. `_sequenced_actions` emits a
  `logger.debug` on the detectable symptom, a run whose first turn is not stamped before its first
  live event. That is a hint, not a verdict: an earlier retry attempt reads the same way with nothing
  wrong.
- **`replay.reconstruct`'s `step_id` sort is the same write order**, and is left alone deliberately:
  every `Timeline` accessor filters to one event type, where write order IS causal order. Its comment
  now says so, and warns that iterating `Timeline.events` across types does not.
- **The guide's ordering rules left ADJACENCY to be inferred, and the inference a reader reaches for
  is out by four orders of magnitude.** A consumer building "which tool calls shared a turn" from
  runs of consecutive `step_id` measured a burst-parallelism ceiling of 90.5% where the answer was
  0.0037%, the alarming number being the wrong one: the `main_step` batch lands last, so a whole
  run's live events carry an unbroken `step_id` range and the grouping collapses the run into one
  burst. The section now separates ORDER from ADJACENCY: `step_id` is a fine order key for live
  events and sturdier than `ts`, while `step_id` ADJACENCY means nothing and turn grouping must come
  from timestamp gaps.

### CI

- **`install-check.yml`: the first job that installs the PUBLISHED artifact, and the first that runs
  on macOS.** Neither "what PyPI actually serves" nor "green on Linux, red on macOS" had an
  instrument before it. Prompted by a downstream consumer who hit a macOS-only install failure their
  all-Linux CI structurally could not see. Measured before adding: a fresh macOS install of the
  published 1.11.1 resolved dspy 3.3.1 + litellm 1.99.0 and passed, so nothing was broken; it is a
  tripwire rather than a fix. It chains off `Release` COMPLETING rather than `release: [published]`,
  demands the exact version just tagged, and is INFORMATIONAL, so a red is fix-forward. See
  `docs/VERIFY.md`.

## [1.11.1] - 2026-09-05

Documentation only: no public name, no behaviour, no schema change. It ships for the reason 1.10.1
did: the docstrings are IN the wheel, and four of them told a builder that `budgets` records the cap
a call APPLIED. It records the cap the LM CARRIES, and this kit ships one LM for which those differ.

### Fixed

- **Four shipped docstrings and the guide claimed `budgets` is the cap "APPLIED".** It is read off
  `lm.kwargs`, as dspy's own `_check_truncation` does, but that rests on an LM's kwargs being what it
  applied, and `ClaudeAgentLM` is the shipped counterexample: the subscription SDK exposes no output
  cap, so it tolerates and IGNORES a `max_tokens=`, which is then staged into `budgets` as a cap
  nothing enforced and which `completion_tokens` can exceed. `_dspy_compat.applied_lm_budget`,
  `task.py:_applied_budgets`, `trace.py:note_budgets` and the guide now all say CARRIES. (1.10.0's
  CHANGELOG entry keeps its original wording, as the record of what was believed at release.)
- **"Nothing can detect this from the trace side" was false.** A reader has two handles.
  `completion_tokens` above the largest per-role cap FALSIFIES the equality and never confirms it,
  which is the asymmetry the flat claim lost, while comparing against one role's cap proves nothing,
  since `budgets` records no model name and `usage` is keyed by model. The second needs no
  attribution: this LM's model key carries the exported `SUBSCRIPTION_PREFIX`. The advice attached to
  the false claim was inverted too: it told a reader to distrust a cap when they did not choose the
  LM, when the auto-routed path passes no kwargs at all and the only way to reach the trap is to
  construct the LM yourself.
- **`configure`'s docstring omitted `max_tokens` from the kwargs an auto-routed subscription role
  drops**, so `RLM_MAX_TOKENS` is silently inert for that role. The upside: no cap is recorded
  either, where a hand-built `ClaudeAgentLM(max_tokens=...)` stages one the call never applies.

## [1.11.0] - 2026-09-05

An LM call's token totals give the context size only when the call made a single API request with a
single sampling iteration, and they never say whether it did. Additive within trace/v1; no public
name moves.

### Added

- **`api_rounds` on a `run_end.payload.usage` call entry**: the provider's own per-iteration
  breakdown, verbatim, when it reports one. Its purpose is the CONTEXT WINDOW SIZE, which
  Anthropic's type documentation says to calculate from the last `message` entry. The field makes
  that answer UNCONDITIONAL rather than possible: the totals coincide with it on an ordinary
  single-request call, and the reading it displaces ("the totals are useless for context") throws
  away an exact number wherever that condition held. Motivating observation: a live run whose last
  of six planner calls recorded 91,514 prompt tokens against 10,591 for the one before, a shape the
  totals alone cannot explain because they cannot separate a grown context from a repeated request.

  **It is not a decomposition of the entry's `prompt_tokens`**, which is the reading it invites. A
  call's token fields accumulate across every API request it made, while `api_rounds` carries only
  the last request's iterations, and a `compaction` entry's tokens are excluded from the top-level
  fields entirely. So summing the rounds does not reconstruct the call, and a context reading takes
  the last `message`/`fallback_message` entry, never a `compaction` one, whose counts report what
  the summarisation cost.

  Two properties, each chosen against a specific failure. **Nested as `{"rounds": [...]}`**, because
  dspy's `UsageTracker` merges usage entries by ADDING same-named values, where a bare list
  concatenates and the mixed case raises `TypeError: int + list` out of `dspy.Module.__call__`
  itself, after a completed run. **Present only for a NON-EMPTY list of objects**, because `all(...)`
  over an empty list is `True` and `[]` is what the CLI's accumulator seeds itself with, so absent,
  null, empty and malformed collapse to one outcome with one meaning: no key. A rejected-but-present
  breakdown logs at DEBUG, so "no run has `api_rounds`" can be told apart from an upstream rename.

  Entries stay in the provider's own vocabulary. Normalising them would collapse the cache split,
  which is what made 1.10.2's bug invisible, and summing every integer in a round double-counts the
  cached half.

### Changed

- **`task.py` records WHY installing the usage tracker before `aforward` is load-bearing.**
  `dspy.Module.__call__`/`acall` auto-total a run when `settings.track_usage` is set and no tracker
  exists yet, so entering the kit's scope first means dspy never takes that branch, and `RLMTask`
  calls `aforward` directly rather than `acall`. Both were true by accident of ordering and are now
  true on purpose: a refactor to `rlm.acall(...)` would arm a crash that discards a finished run.

## [1.10.2] - 2026-09-05

`ClaudeAgentLM` recorded 0.1% of the prompt it actually sent, and manufactured a zero-token call
whenever the SDK reported no usage at all. Both are in the OPTIONAL subscription adapter
(`rlm-harness[subscription]`): no public name, no schema change, nothing else moves.

### Fixed

- **The prompt size read one of the three fields Anthropic splits it across.** The adapter mapped
  `result.usage["input_tokens"]` onto litellm's `prompt_tokens`, but that field is only the part of
  the prompt neither written to nor read from the cache, and the Agent SDK caches the system prompt
  and tool definitions by default. Measured on a live subscription call with a ~2k-token prompt:
  `input_tokens=2`, `cache_creation=2047` on first sight and `cache_read=2047` on the repeat, so the
  adapter recorded **2** where the prompt was **2049**. All three fields are now summed; a provider
  reporting no cache fields is unaffected. The sum is a SIZE and not a cost basis, since the three
  bill at different rates. It does not touch 1.10.0's truncation ratio, which never divides by this
  number.
- **An unreported usage was materialised as three zeroes.** The adapter always passed a `usage=`
  kwarg and litellm turns an empty one into `Usage(0, 0, 0)`; omitting it leaves the attribute off
  and both of dspy's reads then report absence rather than a count. So "the SDK reported nothing"
  reached the trace as "this call used zero tokens", a structural zero indistinguishable from a
  measurement, which `docs/INVARIANTS.md` names as a defect and the guide publishes a promise
  against.
- **Neither token field was read with an int guard**, so a `None` from the SDK reached
  `prompt_tokens + completion_tokens` and raised `TypeError`, failing the whole LM call over a
  missing count. Every field of `result.usage` now goes through one guard, which also excludes
  `bool`.

## [1.10.1] - 2026-09-05

Documentation only: no public name, no behaviour, no schema change. It ships because the docstrings
are IN the wheel: `pip install rlm-harness==1.10.0` gives a builder a `line_numbers=` warning that
argues the wrong way at the moment the flag is flipped.

### Fixed

- **`make_read_file_tool`'s `line_numbers=` warning cited the argument FOR the flag as the cost of
  turning it ON.** Its 17.3% figure was measured on corpora built with line numbers OFF, where no
  gutter existed: that is the SECOND failure, the one line numbers FIX. It now carries the first
  failure's own number (83.16% of guttered non-blank quotes resolving since 1.9.0, 67.2% of
  everything the tool renders once blank-line citations are counted) and points at the guide, where
  both failures can be weighed against each other.
- **The gutter warning was reachable only from where the consequence is explained, not from where
  the flag is flipped.** `make_read_file_tool`'s docstring, the guide's parameter list and
  `make_edit_file_tool`'s `show_snippet` each described their feature and stopped, while the
  interaction with `verify_quote` lived in the grounding section. `show_snippet` is the worst of the
  three because it defaults to **True**: a task using `edit_file` feeds the model guttered text
  whether or not it ever considered line numbers. All three now point at the explanation.
- **`_dspy_compat.py` reported a distribution summing to 384 over a stated 385.** Two populations
  mixed: 363 is successes-only, 21 spans successes and failures. The bins are the 379 successes
  (363 / 0 / 16), and adding the 6 failures gives 364 / 0 / 21 across all 385.

### Changed

- **`usage`'s token ratio is diagnostic after the fact, and whether it gives EARLY warning depends
  on the caller's cap.** 1.10.0's entry below says the ratio "shows a turn APPROACHING the cap" with
  no qualification, and that is left standing as the record of what was believed at release. The
  first production corpus qualified it: 385 runs on one model at a 32768 cap, and the distribution
  has a HOLE, 363 successes below 0.6, ZERO between 0.6 and 1.0, 16 at the cap. There a turn stays
  under ~0.55 or blows straight through and a proximity meter has nothing to point at. But the hole
  is an artifact of a cap set at roughly twice what that model needed: transposing the same bins onto
  a 16384 cap moves 64 of the 379 successes (16.9%) into the empty band, so a tighter cap gives a
  real gradient. Measure your own before building either reading.
- **What the field unambiguously bought, from the same corpus**: 21 of 385 runs (5.5%) hit the cap
  and **16 of those 21 (76%) finished anyway**, because a truncated CODE cell is a `SyntaxError` that
  dspy's own in-loop feedback repairs while a truncated FINAL answer has no handler and kills the
  run. Three quarters of truncation was invisible rather than absent. That also sizes the upstream
  request 1.10.0 refused: extending dspy's feedback path to a parse failure addresses 5 of 21.

## [1.10.0] - 2026-09-04

`run_end` records the token budget that was in force and what each attempt actually spent, so a
TRUNCATED completion stops being indistinguishable from a MALFORMED one.

### Added

- **`run_end.payload.budgets`: the generation cap that was APPLIED, per role.** A consumer's run died
  with `AdapterParseError: LM response cannot be serialized to a JSON object` and read as a small
  model failing to follow the format. It was a `max_tokens` truncation. dspy detects that,
  `_check_truncation` tests `finish_reason == "length"`, and then only `logger.warning`s it,
  discarding the datum before any caller can see it. The exception TYPE is identical either way, so
  this is the misdiagnosis 1.4.0 already documented under `max_tokens`, recurring because nothing
  recorded the one fact that separates them.

  Recorded alongside the token cap: the ITERATION caps (`max_iterations`, `max_llm_calls`,
  `max_output_chars`) and a `dropped` flag saying whether `_build_rlm`'s `except TypeError` fired,
  since that path reverts all three to dspy's defaults and the configured numbers would otherwise
  read as applied. `max_output_chars` matters in its own right: dspy head+tail-caps each REPL output,
  so "the output was cut off" has THREE independent mechanisms.

  Read off the LM, never from `RLMConfig`, because an injected `main_lm`/`sub_lm` is used verbatim so
  the configured cap can be one the call never used. The recorded `key` says which name held it,
  because dspy rewrites `max_tokens` to `max_completion_tokens` for OpenAI reasoning models and a
  reader of the first name alone gets `None` for exactly the thinking-model case. **Named keys
  only**: a trace is a shipped artifact and `lm.kwargs` carries `api_key`.

- **`run_end.payload.usage`: token counts, per ATTEMPT.** `completion_tokens == cap` is a truncation,
  and unlike a boolean the ratio also shows a turn APPROACHING the cap, which is the early warning
  nobody has ever been able to see. Collected through dspy's public usage API, whose tracker the kit
  HOLDS, so the counts survive the exception and the fatal call's tokens are recorded for a run that
  raised, which is the whole point.

  Per attempt, with `turns_recorded` marking the attempt whose turns are in the trace, because
  `run_with_retry` re-runs the whole trajectory and a run whose FINAL attempt raises keeps an EARLIER
  attempt's turns. **Not per TURN, and that is a limit rather than an omission**: `sub_model` falls
  back to `main_model` and dspy propagates the tracker into its sub-LM workers, so planner turns,
  escalations and same-model tool-LM calls land in one flat list under one key with no call id.
  For a distribution over runs use `max(completion_tokens)`, never the SUM, which answers a cost
  question instead.

- **A caller's own `dspy.track_usage()` is REUSED, not shadowed.** dspy installs a tracker only when
  none is set, so installing unconditionally would hand a consumer measuring cost around
  `task.arun(...)` ZERO entries for everything inside. One disclosed cost when the kit installs one
  because you had none: dspy attaches per-prediction usage only when no tracker is installed, so a
  `dspy.Module` a consumer calls from inside a kit run gets `None` from `get_lm_usage()`. The counts
  are still in the tracker and in the trace.

### Not done, deliberately

- **An in-loop recovery for a truncated or unparseable turn** was requested and is refused. dspy does
  expose the seam, `Adapter.__call__`/`acall`, which this kit already subclasses and deliberately
  strips of `JSONAdapter`'s re-call. But a recovery there is invisible to the trajectory: the RLM
  loop never sees it, so the corrective exchange is not a `main_step`, a second unrecorded turn added
  to a failure whose defining problem is an unrecorded deciding turn. The version worth having needs
  the loop, so it belongs upstream.
- **`RUN_FACT_KEYS` is unchanged.** The trace payload gains the fields; `compute_run_facts` does not.
  With per-turn attribution impossible, a `truncated_turns` count would be per-run and weaker than
  its name implies.

## [1.9.1] - 2026-09-02

`tool_total_seconds` measures the wall-clock tool calls OCCUPIED, instead of adding their durations
together and counting a nested call twice.

### Fixed

- **`compute_run_facts`'s `tool_total_seconds` / `tool_wasted_seconds` are the measure of the UNION
  of the tool calls' intervals, not a cross-tool sum.** A tool that records another `tool_call` from
  inside itself produces two CORRECT events describing one stretch of wall clock; adding them reports
  time that was never spent. On a real trace the sum reached **136.5% of the run's own span**,
  impossible for a wall-clock share and produced by this kit's own code. Five traces from one
  consumer moved 42.8 to 23.3%, 83.1 to 46.0% and 136.5 to 69.4%.

  It takes BOTH halves, which is why it went unseen: the key has been a sum since 1.8.0, but the
  double-count needs 1.8.3's auto-timing of the OUTER tool AND an inner call the tool records itself,
  so it could only ship in 1.8.3, 1.8.4 and 1.9.0. A flat tool graph never saw it, and the number
  stays under 100% until the nested call dominates the run.

  Each event contributes `[ts - duration_s, ts]`, which is sound across the two clocks involved
  (`ts` is `time.time`, `duration_s` a `time.perf_counter` delta) because a delta is clock-agnostic
  and fixes the interval's LENGTH, but nothing fixes its POSITION. The clocks differ in RATE, so a
  reconstructed start is displaced by roughly `duration_s x drift`: measured at >= 26.3 and >= 29.9
  ppm, i.e. 7.8 ms and 17.3 ms on calls of 298 s and 577 s. So the union can invent a small overlap
  between strictly sequential calls, in the fifth decimal place against a nesting effect measured in
  hundreds of seconds. `record_tool_call`'s docstring now states the precondition: the envelope `ts`
  must be the END of the measured window.
- **`compute_run_utilization` no longer raises on a `tool_call` whose `payload` is `None`.**
  `dict.get`'s default fires only on a MISSING key, never on a key present with a `None` value, so
  `event.get("payload", {}).get("tool", ...)` raised `AttributeError`. `compute_tool_waste` already
  handled it, and such an event now counts as tool `"?"` with cause *invalid*.

### Changed

- **`tool_total_seconds` no longer equals `sum(w.total_seconds for w in compute_tool_waste(...))`.**
  It is strictly SMALLER once any call nests, and otherwise equal only up to reconstruction error,
  where it can be a few 1e-7 s LARGER because `ts - (ts - d)` is quantised at epoch scale. Do not
  write `assert new <= old`: on a flat run with 24 calls it already fails, by +1.6e-7 s.
  `ToolWaste`'s own per-tool numbers stay SUMS deliberately; it is the cross-tool aggregate that must
  not double-count.
- **A consumer tracking `tool_total_seconds` across the upgrade sees a step**, downward on any run
  with a real nest. `tool_wasted_seconds` changes with it and its derived SHARE can move UP: an `ok`
  call nested inside an `invalid` one reads 0.556 before and 1.000 after. Latent for anyone whose
  failures wrap other calls.
- **The changed value is also written INTO traces** by `TraceRecorder(record_metrics=True)`. Nothing
  is added, removed or re-typed, so trace/v1's additive-only rule is intact, but a corpus spanning
  the upgrade holds two meanings of `payload.metrics.tool_total_seconds` in-file, distinguishable
  only by run date.
- **`compute_run_facts` on a MULTI-RUN list changes its conflation direction**: it already warns that
  a multi-run list conflates, and where that over-added, the union can now silently UNDER-add by
  merging two concurrently-executed runs' intervals. Use `compute_run_facts_by_run`.

### Removed

- `_sum_or_none` (private, unused once both keys move). Its `None`-vs-`0.0` discipline moves into the
  new helper: `None` when nothing carried a duration, decided over ALL tool calls and never over the
  wasted subset, since gating on the subset reports `None` where a healthy run should report `0.0`.

## [1.9.0] - 2026-09-02

`verify_quote` now reads a line-numbered citation as a coordinate claim and verifies it, instead of
searching the gutter's digits as if they were content.

### Added

- **A guttered quote is resolved by coordinate.** 1.8.2 closed the case where a citation of NOTHING
  verified; this closes the one it documented as open, a guttered quote carrying CONTENT searched with
  the gutter DIGITS as literal text, so it matched wherever that number happened to precede the
  line's text, across a mandatory whitespace junction and therefore across blank lines. Rendering
  every non-blank line of every `.py` in this repo and verifying it against its own file found **2
  such matches in 18,761**, both HONEST citations whose content really is at the gutter's line. Both
  now resolve correctly.

  A guttered quote verifies when four things hold: its gutters are consecutive, the line numbers are
  in range, the content sits at exactly the line the gutter names, and that block occurs exactly once
  in the source as a contiguous line sequence. Otherwise the ordinary search runs.

  **The gutter is used, never stripped.** Stripping and searching the remainder, the repair this
  function refused for four releases, accepts a citation naming the WRONG line whenever the remainder
  appears elsewhere. Both halves are load-bearing: without uniqueness a bare position check is WORSE
  than searching, because 16.84% of non-blank lines here recur in their own file, so a fabricated
  coordinate verifies at roughly 0.15% against 0.000% for a plain search; without exactness a
  fabricated INDENTATION level verifies, since 2.16% of lines here are exact-unique but identical
  after stripping, and in Python indentation is semantics. With both, fabrication is closed by
  construction. Uniqueness is a contiguous LINE SEQUENCE and not a substring count: one residual's
  content is `)`, with hundreds of substring hits and one whole-line hit.

### Changed

- **A coordinate-verified `MATCH` means something different, and says so.** The source holds the
  CONTENT at that line, but the quoted bytes, gutter included, are not a substring of it. A caller
  re-deriving grounding host-side with `quote in source` must branch on the text; the `MATCH:` prefix
  is unchanged for callers that branch on that.
- **`normalize_whitespace=False` skips the coordinate path.** Byte-exact mode means no
  interpretation, and reading a gutter as a coordinate is one. It is also the lever when `source` is
  itself a numbered listing, a shape found in none of the tens of thousands of local text files
  scanned though `cat -n` and `nl` emit it.
- **Two pinned test verdicts move, and that is the feature.** A quote of `"     1\tx = 42"` against a
  source whose line 1 is `x = 42` was a MISMATCH; it is now a coordinate-verified MATCH.

### Not a fix: a constraint on the new code

- **The gutter is bounded to nine digits, and that is why nothing raises.** `verify_quote` documents
  that it never raises, and on CPython 3.11 `int("9" * 4301)` raises `ValueError: Exceeds the limit
  (4300) for integer string conversion`. No released version ever converted a digit run, so this
  fixes no regression; an unbounded `[0-9]+` in the NEW recognizer would have introduced one.
- **The closest-line hint on a failed coordinate check was considered and left alone.** A guttered
  quote that falls through is diffed with its gutter attached, which depresses the similarity ratio
  for exactly this class. Hinting with the parsed content is a change to the MISMATCH path with its
  own verdict surface.

### What this does NOT close

16.84% of non-blank lines recur in their own file, and a citation of one of those stays uncoordinated:
32.8% of everything `read_file` renders, once blank-line citations refused by the 1.8.2 guard are
counted. Those keep today's verdict, and that class contains no wrong-line matches to inherit: every
one of the 18,759 non-residual honest quotes was already a MISMATCH.

## [1.8.4] - 2026-09-02

A failed run's trace now says why it failed, and, separately, stops losing the event that says so.

### Fixed

- **A lone surrogate anywhere in a payload lost the event.** `record()` json-dumps with
  `ensure_ascii=False` into a handle that had STRICT error handling, so a single unencodable character
  raised `UnicodeEncodeError` out of `record()` and nothing was written. Reproducible on shipped code
  with nothing exotic:

      rec.record("main_step", {"code": "x = '/data/caf\udce9'"})   -> UnicodeEncodeError

  `os.fsdecode`, a `surrogateescape` decode, and a model completion embedded in a dspy adapter error
  all produce them. The handle now opens with `errors="backslashreplace"`, which round-trips
  byte-exactly through `load_events` and leaves ordinary text alone, since the handler fires only on
  characters that cannot be encoded at all. `run_end`'s `error` survived this only because `repr()`
  happens to escape surrogates.

### Added

- **`run_end.payload["error_chain"]`: the causes below the outer exception.** `run_with_retry` raises
  `RLMTaskError(...)` **from** the last real failure, so the cause is chained on the object and the
  `repr()` that was all `run_end` recorded drops it, leaving a failed run's trace saying only that it
  had failed. **Across the nine-consumer fleet that was 15 of 15 recorded failures with no
  recoverable cause.**

  Each frame is `short_error(e)`: `Type: message`, head and tail kept, bounded near 600 characters.
  The outer frame is not repeated, since `error` already holds it. Written only when a chain exists,
  so a reader can tell "no cause" from "could not build one". Never a traceback, which would name
  every frame's file and line. Capped at five frames, truncating the OUTER end so the root cause
  survives a deep chain. The walk follows `__cause__`, else `__context__` unless
  `__suppress_context__`; the kit has zero of the latter (AST-verified) and dspy, litellm and httpx
  all raise with `from`.

  **Unconditional, not opt-in, and the `RLM_TRACE_METRICS` precedent does not apply.** That one
  defaults off because its facts are DERIVABLE from the events. A cause chain exists only on the live
  exception and is gone the moment `__exit__` returns. Gating it would also repeat what 1.7.0 and
  1.8.3 each shipped a fix for: a field that depends on someone opting in is missing for someone.

  **Two cautions before forwarding a frame.** Unlike `error`'s `repr`, a frame is not guaranteed
  single-line: pydantic and dspy adapter errors are multi-line. And an exception message can carry a
  URL with a query-string token; the kit has no scrubber and `short_error`'s cap is the whole
  mitigation. The exposure already existed for `error`; the chain widens it to third-party frames,
  which is where such a token most often lives.

## [1.8.3] - 2026-09-01

Every tool a task hands the model now records how long it took, without its author doing anything.
Two documented rules are reversed to make that true, and both reversals have the same cause.

### Fixed

- **`duration_s` existed only where its author remembered, which is the `sub_call` failure one field
  over.** Six of the kit's tool sources measured themselves; the filesystem and knowledge tools, 27
  `record_tool_call` sites across `fs.py`, `edit.py`, `archive.py` and `skills.py`, did not, so
  `compute_tool_waste`'s `*_seconds` read `None` for them everywhere. A consumer could not fix it
  either: wrapping the callable to add a duration would emit a SECOND `tool_call` and double
  everything derived from it, so the only place to fix it was here.

  `RLMTask._build_rlm` now wraps every tool it hands the model, the same seam and reason as 1.7.0's
  automatic `sub_call` wrapper. The wrapper publishes a start time and **records nothing itself**, so
  it cannot double-count; `record_tool_call` fills `duration_s` from it only when the caller passed
  none, so a tool that measures itself keeps its own tighter figure.

  **What it deliberately does not reach**, each failing back to an absent field rather than a wrong
  one: a `dspy.Tool` OBJECT (a pydantic model with no `__name__`, so wrapping would register it as
  `timed` and two would abort the task with "Duplicate tool name"; MCP records its own duration, but
  a `dspy.Tool` a CONSUMER builds does not and must pass `duration_s` itself); a coroutine function,
  because dspy branches on `inspect.iscoroutinefunction`, which does not follow `__wrapped__`; a
  callable class instance and a `functools.partial`, neither of which `functools.wraps` can wrap
  without changing what dspy registers; and a GENERATOR FUNCTION, wrapped like any other yet
  recording nothing, since calling it only builds the generator and the wrapper releases the start
  time before the body ever runs.

  **The fill is matched on the tool's name, and that is load-bearing.** Only what the task hands the
  model is wrapped, so a COMPOSITE tool would otherwise charge its whole window to every event
  recorded beneath it: measured before the check existed, two zero-cost `read_file` calls inside a
  0.25 s tool each reported 0.25 s, tripling `total_seconds`. That is worse than the `None` it
  replaces, so a mismatch fills nothing.

  Applied at the task seam, which is safe for the annotations DESPITE the distance rather than because
  of it: every `tools/*.py` uses `from __future__ import annotations`, so the annotations
  `functools.wraps` copies are strings that resolve only in the defining module, and they survive
  because `typing.get_type_hints` walks `__wrapped__`. A CPython behaviour, which is why it is tested
  rather than assumed.

### Changed

- **A refused call now carries a duration.** It used to record none, on the argument that a blocked
  URL never touched the network so a ~0 would be noise. `None` means "nobody measured", so spending
  it on "measured, and it was instant" makes the two indistinguishable: the mistake 1.7.0 shipped a
  release to correct.
- **`grep_files` is no longer exempt from timing, reopened by its own terms.** Its exemption rested on
  a measurement (n=146, median 0.029s, max 0.746s) and named "a pathological regex over a large tree"
  as what would reopen it. Re-measured on a consumer deployment across nine real repositories, 7
  patterns x 3 runs each: **median 744 ms, p95 4.8 s, max 6.3 s on a 2,110-file repository**, about
  40% of all sandbox execution time against that corpus. It does not scale with file count, so the
  driver is bytes and match count. The old number was not wrong; it was taken on a corpus with no
  large repository in it.
- **Do not average a `compute_tool_waste` figure across this upgrade.** A tool that reported `None`
  before reports a real number after, so a corpus spanning the boundary mixes "unmeasured" with
  "measured" in one denominator. `run_start.rlm_harness` is what separates the cohorts.

## [1.8.2] - 2026-09-01

One correctness fix in shipped code. It is model-visible: dspy builds a tool's description from
`func.__doc__`, and `verify_quote` is registered directly as a REPL tool, so its refusal text and its
docstring reach every consumer's model on every call.

### Fixed

- **A quote carrying only a line number verified against almost anything.**
  `make_read_file_tool(line_numbers=True)` renders a line as `f"{n:>6}\t{line}"`, so a BLANK line
  renders as `"     7\t"`, whose `.strip()` is `"7"`: non-empty, so it passed the empty-quote guard,
  and the search reduced to the bare pattern `7`.

      verify_quote("x = 42\n\ny = 1\n", "     2\t")
      -> MATCH: found at line 1 (char 5)

  A citation of nothing verified, at a line the citation never claimed, and the guard's own stated
  reason for existing describes that case exactly. It now covers a second shape: a quote whose every
  non-blank line is a bare number, refused before any search with its own message. The rule reads the
  whole line loosely on purpose, because the render is not what arrives: a model trims the trailing
  tab, writes a space for it, or keeps the newline. ASCII digits only, since `\d` accepts fullwidth
  and Arabic-Indic numerals, which are content here rather than coordinates. It encodes no
  line-number format, so `grounding.py` stays independent of the tools that render one.

  **This closes the fully-blank case, not the whole class.** A guttered quote carrying content is not
  refused, and the gutter NUMBER is then searched as literal content, so it matches wherever that
  number precedes the line's text, including across a mandatory `\s+` that spans blank lines. From
  this repo's own suite, a quote claiming line 42 of `tests/test_async.py` verifies at line 39,
  because line 39 ends `== 42`. Measured by rendering every non-blank line of every `.py` here: 2
  false matches in 17,412 quotes, about 1 in 8,700. Closing them needs the gutter-stripping repair,
  deferred because a position-checked design was built, audited, and found to verify FABRICATED
  citations on any file containing a form feed.

  **What this costs.** An all-digit quote no longer verifies even when the digits are genuinely in the
  source, so `verify_quote("port = 8080", "8080")` is refused, as is a column lifted from a numeric
  file. For a short number that is the point; for an 18-digit identifier it is a real loss. The rule
  is blunt on purpose: it cannot tell a coordinate from a datum, and the failure it prevents is worse
  than the one it causes. It was 0 of 1,363 citations in a consumer corpus.

### Docs

- **Line numbers and `verify_quote` are complementary, not alternatives**: a consumer read them as a
  choice, turned numbers off to keep verification passing, and paid for it with 59 of 411 stored
  citations quoting the text verbatim at the wrong line. Turning them back on and re-running the same
  task moved coordinate corrections from 21.4% to 0.0% (15 of 70, then 0 of 39; P = 8.2e-05 against
  the prior rate). Read that as a proportion and not a paired experiment: the second run planned a
  different outline, so it is 11 artifacts against 6 and the citation counts differ. The rule is which
  string goes where: the rendered text to the model, the raw file to the verifier.
- **The README's Status section no longer restates the current release.** It had fallen five versions
  behind while claiming to describe the current one, and that file is the PyPI long description, so
  the stale text was the first thing a reader saw.

## [1.8.1] - 2026-08-30

Documentation and test only. No behaviour change, no API change: every 1.8.0 call path is
byte-identical.

### Docs

- **`budget_exhausted` now documents what actually establishes it, and what it cannot answer.** 1.8.0
  shipped the field with its evidence resting entirely on `ScriptedInterpreter`, which says nothing
  about whether the real sandbox path reaches that branch the same way. A consumer ran all three
  states against `dspy.PythonInterpreter` on deno 2.8.2, scripting only the LM, and the field
  discriminated. The docstring now records that, the two traps that fake a negative result (the
  forced-final path makes a SECOND LM call for the task's output field, so a scripted LM one turn
  short dies in `extract` and the marker looks lost; and a `True` without a submitting control run is
  not a measurement), and the boundary that is a product fact rather than a defect: the trajectory is
  written after `aforward()` returns, so a SIGKILLed job, the case an operator actually asks about, is
  exactly the one this reports `None` for.

  **These notes were one commit past the `v1.8.0` tag**, so anybody who installed 1.8.0 and ran
  `help()` saw none of it. Caught by a consumer that checked the installed package before writing "the
  kit documents this" into its own README.

### Tests

- **The forced-final test had no control run.** It asserted only that a run which never submits carries
  the marker, which a dspy writing that string on every run would also satisfy. It now drives a
  submitting run and requires the marker to be absent there. Verified additive: deleting the control
  leaves the suite green.

## [1.8.0] - 2026-08-30

The kit now computes the generic half of a rubric's facts, so a consumer supplies only its domain
half. Three new public names, one optional payload field, nothing removed or re-typed.

### Added

- **`compute_run_facts(events)` / `compute_run_facts_by_run` / `RUN_FACT_KEYS`.** `rubric.py` always
  gave you the SHAPE of a rubric, while every consumer hand-derived the facts to feed it: two
  consecutive stages of one pipeline with the middle one missing. `RUN_FACT_KEYS` is a closed, public
  tuple the dict is BUILT against, so a new key cannot appear without a diff to a SemVer-governed
  name. That mechanism, rather than a promise in a docstring, is what keeps a reward-shaped scalar out
  of the source of truth.
- **`budget_exhausted`**: did the run stop because its ITERATION budget ran out? Read from the marker
  dspy writes on its own fall-through branch, which the kit has always recorded, so it needs no
  configured cap staged into the trace, works on every trace ever written, and avoids the
  `main_steps >= cap` false positive on a run that submits on its last allowed turn. Tri-state:
  `None`, never `False`, when there is no `final` event or its reasoning is absent.
- **`fence_refused_turns`**: turns dspy refused to execute over a markdown fence tag. **Named for the
  mechanism, because the obvious cause is wrong.** Running dspy's own stripper over three real corpora
  found 60 refusals and **zero** that start with a fence; 55 of the 60 are valid Python assigning a
  documentation page whose text contains a fenced example, because dspy's stripper scans the whole
  cell including string literals. A consumer read the same number as format non-compliance and spent
  two prompt generations suppressing the code blocks its own pages needed.
- **Optional snapshot into the trace, OFF by default.** `TraceRecorder(record_metrics=True)` or
  `RLM_TRACE_METRICS=1` folds the facts into `run_end.payload["metrics"]`, additive within `trace/v1`.
  Computed by re-reading the file just written and filtered by `run_id`, so the snapshot is
  consistent-by-construction with the bytes beside it. **Emitted only when that re-read finds this
  run's own `run_start`**, since `load_events` returns `[]` for a rotated file or a mismatched id and
  an all-zero dict would be indistinguishable from a measured zero.

### Internal

- `_dspy_compat` gains `python_fence_langs`, `forced_final_marker` and `dspy_refuses_fence`. The three
  are not symmetric and the tests say so: the fence-tag SET is a dspy module constant, so its test
  asserts the introspection path resolves rather than the value; the forced-final marker is a bare
  literal with no constant behind it, so its test drives a real forced-final run; and
  `dspy_refuses_fence` is a declared verbatim mirror of a `_`-private dspy parser, cross-checked
  against that function. A regex shortcut was measured at 1,764 disagreements and 3,855 crashes over
  20,016 cells, dying on a bare fence, the commonest shape, so the mirror is not optional.

## [1.7.0] - 2026-08-29

A sub-LM escalation now records itself whether or not the consumer asked, and the sub-LM wrapper hands
dspy back the response SHAPE dspy handed it. No new `__all__` entry; `trace/v1` gains no event type,
envelope key, or payload field.

### Fixed

- **`intercept_sub_lm` broke a sub-LM that returns dspy's typed `LMResponse`.** The wrapper collapsed
  anything non-list into `[outputs]`, so an `LMResponse` became `[LMResponse]` and dspy raised
  `Sub-LM response must contain text`. Invisible on the default path, fatal under
  `dspy.context(experimental=True)`. Both the read and the rebuild now live in `_dspy_compat` rather
  than encoding dspy's convention at the call site, which is why no test could see this expire. **A
  shape the shim does not RECOGNISE is returned untouched so dspy raises its own error**: rebuilding it
  converts a loud failure into a silent empty completion that would reach the planner and then the RL
  data as a real escalation answer.
- **`model_as_tool` had the same defect** sixty lines away: `outputs[0]` on an `LMResponse` handed the
  model `str(LMResponse)`, the whole repr, and wrote it to the trace as the tool's result.
- **Substituting text into an `LMResponse` no longer duplicates it.** `LMOutput.text` JOINS every text
  part, so replacing only the first left the rest appended (`"AB"` round-tripping to `"ABB"`). Thinking,
  tool-call, citation and refusal parts and every sibling field survive.

### Added

- **Every sub-LM escalation is traced automatically.** The invariant has always said a sub-LM call "is
  recorded as a `sub_call`"; it was true only when the consumer remembered to call `intercept_sub_lm`
  itself, since a plain `dspy.LM` is invoked by dspy directly and recorded nothing. `RLMTask` now wraps
  a plain `sub_lm` at the same per-run seam that binds the recorder.

  **Not a hypothetical gap.** Surveyed across the consumer fleet, four projects never wrapped, and two
  of those had corpora, 141 traces, in which `sub_call` was identically zero, indistinguishable from
  "measured, and the model never escalated". That ambiguity got into a design decision in this repo:
  the speculative-tool-calling deferral cited the zero as evidence the model never escalates. Re-derived
  from code content the real rate was 0.15%, and one of those escalations proved to be a 235.5s call.
  **An absent event is not a measurement.**

  A consumer with its OWN recording wrapper opts out by declaring `records_sub_call = True` on it,
  probed with `is True` rather than truthiness, because `getattr` on a mock manufactures a truthy
  attribute for any name and a truthiness probe would silently skip it. Auto-wrapping never raises: a
  sub-LM it cannot wrap is used bare with a warning, since it is an observability convenience the caller
  did not ask for.

### Changed

- **Traces from a consumer that never wrapped gain `sub_call` events they did not have**, carrying the
  escalation prompt (`input`, truncated to 4,000 chars). A corpus spanning the upgrade is not
  homogeneous, and `run_start.rlm_harness` (1.6.0) separates it.
  `metrics.compute_run_utilization`'s `sub_calls_total` moves from an unmeasurable zero to a real count,
  and `export_actions` gains `kind="sub"` records, which is the point: a trainer doing credit assignment
  previously could not see an escalation that happened. `export_sft_turns` / `export_rl` are unaffected.
- On the automatic path `attempt` is structurally always `1`, and `raw` is now always a string or `None`,
  `None` meaning the shape was not recognised, where a legacy dict output used to be written verbatim.
- **A duck-typed sub-LM returning a bare `str` now fails where it used to work.** The old `[outputs]`
  normalisation turned `"hello"` into `["hello"]`, which dspy accepts. That is the same rule that stops
  a silent empty completion and is the right default, but for this one input it converts a working call
  into a hard failure. A sub-LM deriving from `dspy.LM` is unaffected.
- A consumer driving `dspy.RLM` directly, without `RLMTask`, gets none of this.

### Upgrading: check the upgrade actually took

This release is only visible as a change in what traces CONTAIN, so a silent no-op upgrade produces
exactly the wrong conclusion: "the events did not appear" rather than "I am still running the old
version". One way that happens, verified rather than assumed:

    # pyproject.toml bumped to 1.7.0, lockfile still pinning the old version
    uv sync --frozen   ->  exit 0, installs the OLD version, no warning anywhere
    uv sync --locked   ->  exit 1

`--frozen` means "sync without updating the lock" and checks nothing; `--locked` asserts the lock agrees
with the manifest. The same shape exists for any lockfile workflow: bumping the manifest is not the
upgrade, re-resolving is. **Confirm at runtime**, via `run_start.rlm_harness` in a new trace or
`python -c "import rlm_harness; print(rlm_harness.__version__)"` from inside the deployed environment.
**Not with `uv run`**, which re-locks implicitly and so repairs the drift it is being used to measure,
manufacturing the reassuring answer.

### Retracted

- The 1.6.0 entry stated that a consumer "records **zero `sub_call` events, in every run**: the model
  never escalates to the sub-LM at all." **That inference was wrong**, and it is the exact failure this
  release removes: the zero measured that consumer's wiring, not its model.

## [1.6.1] - 2026-08-29

Two correctness fixes in shipped code. No new public name, no new payload field, no schema change.

### Fixed

- **A root turn's recorded `ts` could come from an earlier turn, and it reached a rendered UI.**
  `Adapter.__init_subclass__` re-wraps `format` and `parse` with `with_callbacks` for EVERY subclass,
  whether or not that subclass redefines them, so each subclass level adds a callback fire that a
  `super()` call then traverses. Measured, one root turn:

      stock `JSONAdapter`                          1 fire
      `runtime._LenientJSONAdapter` (the DEFAULT)  2   (it calls `super().parse`)
      a consumer subclass overriding NOTHING       3
      ...that also calls `super().parse`           4

  **The three-fire row is the one to read**: subclassing the kit's adapter to set a single class
  attribute, overriding no method at all, was enough to add a fire, which is not what anyone would
  predict from "it calls `super().parse`". A fix that divided by two would have left that consumer
  broken while passing every test.

  So under the DEFAULT adapter every root turn fired `task._MainStepTimer` TWICE with identical outputs,
  and `record_main_trajectory` matches a turn to its live stamp by `reasoning`, so the surplus stamp was
  claimable by any LATER turn repeating that string, which a retry loop does. Measured across 85 real
  traces: all 12 with a `ts` inversion had a duplicated reasoning and none of the 58 with unique
  reasoning did; 2.1% of per-turn deltas came out NEGATIVE, and a consumer rendered one as a
  **-338.7s** turn duration.

  `_MainStepTimer` now stages the OUTERMOST parse only, via a per-thread depth from the public
  `on_adapter_parse_start`/`on_adapter_parse_end` pair, which makes the match an identity map. Fixing it
  in the matcher was tried and rejected: it cannot repair ADJACENT duplicate turns, where it merely stops
  the delta going negative while the stamp stays ~0.1s wrong, trading a loud failure for a silent one. If
  a future dspy stops firing `on_adapter_parse_start` the depth never rises and behaviour degrades to
  exactly what it was before, never to staging nothing.
- **`record_main_trajectory`'s two matchers now scan forward only**, defence in depth rather than the fix
  above. Trajectory order is chronological order, so a cursor parked past the previous match makes that
  an enforced property. `_match_exec` had no demonstrated defect but gains the rule for one real case:
  dspy runs a setup `execute()` before the turn loop whose duration a turn with a colliding code string
  could otherwise claim.
- **`verify_quote` refused correct citations at non-word junctions.** Whitespace runs were joined with
  `\s+` uniformly, so a quote that reflowed a line break beside a delimiter failed:

      source  x = """One line.\nAnd another."""
      quote   """One line.\nAnd another.\n"""      -> MISMATCH, wrongly

  The joiner is now junction-aware: `\s+` between two word characters, so `foo bar` still cannot verify
  against `foobar` (the false-positive direction is the worse one and stays closed), and `\s*` elsewhere.
  Word-ness uses Python's UNICODE `\w` deliberately: `你好 世界` keeps requiring its space against
  `你好世界`, which an ASCII character class would have silently started accepting. Found by inspection,
  not by a failure: across ~479 real citations the old and new rules never disagreed, so this is a
  confirmed-real but confirmed-harmless defect on today's corpora.

### Changed

- **`exec_duration_s` coverage may move slightly.** Under the forward-only cursor a turn whose only
  matching entry sits before the cursor loses its match, so the field can be ABSENT where it was present
  and a `ts` can fall back to flush time. Both are optional in `trace/v1` and no reader breaks, but a
  consumer tracking coverage will see the number change.
- **`verify_quote` can now report an EARLIER occurrence.** Loosening a junction lets a match start where
  it previously could not, so the offset in `MATCH: found at line N (char M)` moves: `a . b` against
  `a.b ... a . b` reported char 8 and now reports char 0. The line number is often unchanged, so this is
  not visible from a line-level check.

### Docs

- **New "Reading a trace: the ordering rules" section** in the guide. `main_step` events are written in
  one block after the run, so a `tool_call` precedes them in file order while being chronologically
  later (70 of 76 traces); `payload["turn"]` is authoritative and file order already matches it (72 of
  72); `ts` places turns against tool calls and nothing else. Written because a consumer reading these
  traces concluded "sort by `ts`", which reorders turns.
- **Corrected the claim that every local tool is sub-millisecond.** `make_grep_files_tool` ships
  `per_match_timeout_s=1.0` and `max_total_time_s=30.0`, so it is not sub-millisecond in principle and
  `compute_tool_waste` is blind to its worst case. It stays untimed because it is sub-millisecond in
  practice where measured (n=146, median 0.029s, max 0.746s, zero calls over a second).

## [1.6.0] - 2026-08-27

Three new public names and three new optional `trace/v1` payload fields, all additive. No behaviour
change to any existing call path.

**This release is the groundwork a measurement asked for before the feature it was scoping.** 1.6.0 was
going to be speculative programmatic tool calling: parse the REPL code as the Root LM streams it,
pre-launch the tool calls it contains, serve them from cache. Measured against ~400 real runs from the
downstream fleet before any of it was written, and re-derived by an independent audit, there was almost
nothing to speculate:

- The fleet's dominant tool, 80% of its wall-clock, is a **serial repair loop**, each spec built from
  the previous result. 913 call sites in the corpus; exactly **one cell** ever contains two independent
  ones. Speculation ceiling there: **0.06-0.62%**.
- The newest and heaviest consumer (76 runs, 17.9 turns/run) records **zero `sub_call` events, in every
  run**: the model never escalates to the sub-LM at all.

These are numbers about two workloads at one point in time, not a verdict on the technique: a workload
that fans out, the map-reduce-over-chunks shape the RLM paper describes, would read completely
differently, and the fields below are what would show it. What the same investigation found instead is
that **this kit cannot be measured from its own traces**:

- 99.8% of the heaviest consumer's wall-clock landed in one opaque bucket, the gap before a
  `main_step`, which mixes root-LM GENERATION with sandbox EXECUTION. Different fixes, nothing
  separating them.
- Not one of the 3,329 `tool_call` payloads in the corpus carried a duration, so every wall-clock
  attribution had to infer durations from inter-event gaps, which charges a whole turn's model
  generation to that turn's first tool call. **Every number produced against this corpus before 1.6.0
  had that error.**
- No trace said which kit wrote it. `schema` is the FORMAT version. **Most of the corpus predates
  the fleet's move to a released version and there is no way to tell which parts**, so anyone
  re-analysing it cannot split it by kit version at all.

### Added

- **`run_start.payload["rlm_harness"]`**: the kit version that wrote the trace, beside `meta` rather
  than inside it, since `meta` is the caller's namespace.
- **`tool_call.payload["duration_s"]`**: an explicit optional parameter on `record_tool_call`, written
  only when given. The shipped tools whose cost is a WAIT on something outside this process pass it:
  `fetch_url`, `web_search`, `run_command`, `git_clone` (spanning both attempts when the credentialed
  fallback runs), `model_as_tool`, and every MCP tool. A local read/grep/edit does not, so the metric
  says "not recorded" rather than "free". Enforced, not remembered: `tests/test_tool_durations.py`
  requires every `make_*` in `rlm_harness.tools.__all__` to be classified as outbound-and-timed or
  exempt WITH a written reason, because `git_clone` and `model_as_tool` both shipped without a duration
  in this release's own first draft. For the two BASE factories the kit cannot record it:
  `make_model_tool` / `make_harness_tool` are deliberately side-effect-free, so the consumer's wrapper
  owns the `record_tool_call`, and one `duration_s=` from there is what makes the 80% visible.
- **`main_step.payload["exec_duration_s"]`**: how long the sandbox spent on that turn. Staged by the two
  interpreter wrappers the kit owns and **matched onto turns by the CODE that ran, never by position.**
  A turn does not always reach the sandbox: dspy raises `SyntaxError` out of `_strip_code_fences` for an
  explicitly non-Python fence tag and records that turn without calling `execute()`, so a positional zip
  credits the skipped turn with the NEXT turn's time and shifts every one after it, a confidently wrong
  attribution with nothing to signal it. An interpreter a caller injects directly is not wrapped, so its
  turns carry the key ABSENT rather than a wrong zero.
- **`compute_tool_waste` / `compute_tool_waste_by_run` / `ToolWaste`**: per tool, calls split by outcome
  and what each outcome cost. The number nobody had: on this corpus **57% of all tool wall-clock produced
  output the consumer's own validator rejected**. For scale, a `max_consecutive_invalid` of 2 instead of
  5, a knob `make_model_tool` already ships, would have saved 4.53h of 20.6h there, roughly 2000x the
  speculation ceiling, available today by changing one number.

  Two things it refuses to do. It never reads `ok` directly, since outcomes come from `payload_cause`
  because `ok` is frequently ABSENT on an endpoint-failure payload, so a naive counter absorbs
  infrastructure failures as content declines, **a mistake that has shipped four times**. And it never
  infers a duration from event gaps: `*_seconds` is `None` for anything unmeasured, because `0.0` would
  read as "measured and found to be free".

### Deferred to 1.7.0, with what was learned

Speculation itself, and the `speculatable()` marker that goes with it: a public marker with no engine is
dead surface, and post-1.0 it would be SemVer-frozen from the day it ships.

**Scope note, because an earlier draft of this entry got it wrong.** The upstream technique is NOT
sub-LM-only. Its gate is SIDE EFFECTS, and it names search APIs alongside sub-agents as the canonical
high-latency target, so `fetch_url` and `web_search` are squarely in the intended set. What excluded them
HERE is a stricter, separate concern: a speculation launched and then discarded has already been observed
by the remote end, and nothing at commit time unsends it. That is a POLICY judgement belonging to the
consumer, through an explicit opt-in, not a technical impossibility. `make_harness_tool` is the one
genuine permanent exclusion: a cached result would replay a `child_run_id` pointing at a different child
rollout.

Streaming is deferred with it, and four defects in that path were verified while scoping it, two of which
silently break documented invariants. `dspy.streamify` runs the program under an anyio task group and
anyio does not unwrap a single child exception, so `SandboxCancelled` arrives as an `ExceptionGroup`,
`_retry.py`'s `except non_retryable:` stops matching, and **a caller-driven cancel gets RETRIED**;
`is_fast_fail_lm_error`'s `isinstance` fails the same way. Also `StreamListener` defaults
`allow_reuse=False` so it streams turn 1 only; setting `send_stream` hijacks a consumer's own
`dspy.streamify`; and `streamify` captures `settings.callbacks` at construction, dropping
`_MainStepTimer` so every `main_step` silently reverts to a flush timestamp.

## [1.5.0] - 2026-08-27

One new public name and two corrected dependency floors. **The headline is a correctness fix, not a
feature**: on the MCP SDK major a fresh install resolves today, a FAILED MCP tool call was reported to
the model, and recorded in the trace, as a SUCCESS. `trace/v1` is untouched.

Both floors move, `dspy>=3.3.1` (was `>=3.3.0`) and `mcp>=1.8.1` (was `>=1.0`). **Neither is a
breaking change for a consumer: nothing pins dspy or mcp directly.** Verified on Python 3.11 and
3.13, and on mcp 1.8.1 (the declared floor), 1.28.0 (the lock) and 2.1.1 (the newest).

### Fixed

- **An MCP tool failure read as a success (mcp SDK 2.x).** The SDK renamed its model fields
  camelCase to snake_case at 2.0 and kept the old spellings only as pydantic *serialization* aliases, so
  attribute access under the old names no longer resolves. `rlm_harness/mcp.py` read three of them:

  | read | on 2.x | consequence |
  |---|---|---|
  | `Tool.inputSchema` | `input_schema` | `AttributeError`: `mcp_tools()` died outright |
  | `getattr(result, "isError", False)` | `is_error` | **every failed tool call reported `ok`** |
  | `getattr(result, "structuredContent", None)` | `structured_content` | structured results dropped |

  Only the first failed loudly. The second is the one that matters: the model was told a failing tool had
  succeeded, and `record_tool_call` wrote `ok=True` into the trace, so a dataset built from those
  rollouts learned from them. A fourth shape had to be handled with them, since 2.x widened
  `call_tool`'s return type to a union whose other arms carry no `content` or error flag;
  `_is_tool_result` recognises those BEFORE the flag is consulted, which would otherwise have
  reintroduced the same defect through its own fix.

  All three renames now go through one `_sdk_field` accessor reading both spellings. It returns a
  `_MISSING` sentinel rather than a default, deliberately: `structured_content` is typed `Any` on 2.x so
  `{}` / `0` / `False` are legitimate VALUES an `or`-chain would discard, and a
  `getattr(obj, name, False)` is exactly what turned the NEXT rename into a wrong answer instead of an
  error. A result carrying no error flag under either spelling now logs a warning once instead of being
  assumed successful.

  **Why no test caught it:** the three fixture servers imported `mcp.server.fastmcp.FastMCP`, which does
  not exist on 2.x, so the suite could only ever run against 1.x, and the error flag was covered
  exclusively by `SimpleNamespace` fakes spelling it `isError`. The fixtures now build against whichever
  major is installed and a live server that actually raises pins the error path end to end.
- **`RLM_REQUEST_TIMEOUT` was a silent no-op on the Claude-subscription route.** It becomes
  `dspy.LM(timeout=...)`, which an auto-routed `ClaudeAgentLM` never sees, so a consumer could set it,
  see no error, and believe a route was bounded. `configure()` now warns, naming
  `configure(main_lm=ClaudeAgentLM(model, timeout_s=...))` as the seam that does choose it. It is
  deliberately NOT forwarded as `ClaudeAgentLM(timeout_s=...)`, which was the obvious fix and is wrong:
  `request_timeout_s` bounds one HTTP request with dspy and litellm retrying around it, while
  `ClaudeAgentLM.timeout_s` is an end-to-end per-call deadline that INCLUDES time queued behind that
  SDK's concurrency semaphore. Under `llm_query_batched`'s thread fan-out, a value generous per request
  would make queued sub-LM calls time out from waiting alone. One number cannot mean both.
- **The action prompt described the wrong runtime for every non-Pyodide interpreter.** dspy 3.3.1 renders
  an "Execution environment:" section from `interpreter_factory.execution_instructions`, and the kit
  supplied its interpreter POSITIONALLY, so dspy read the attribute off its own default
  `PythonInterpreter` and told every run that subprocesses and native extensions are unavailable,
  including a `container` run, whose entire reason to exist is that they are. Nothing went red; the model
  simply stopped trying. The kit now passes an `interpreter_factory` that is a metadata CARRIER only,
  which raises if ever invoked, on the premise that dspy never does.

### Added

- **`short_error`**: head-and-tail elision for a caught exception, so a giant `AdapterParseError` becomes
  one readable log line. It existed as `_retry._short_error` and is public because two independent
  consumers had reached into the private module for it, which is this project's stated trigger for
  promoting a named hook. Its BEHAVIOUR is frozen, not its output string. It also no longer raises when
  an exception's own `__str__` does, since every call site is an `except` block. And the length bound it
  promises is one it now keeps: at `limit <= 1` the head/tail split left `tail == 0`, and `text[-0:]`
  slices the WHOLE string, so the smallest budgets produced the longest output. Found by holding the code
  to the contract the docstring had just frozen.
- **`mcp-latest` in `dspy-latest.yml`** (now "newest deps") and **`mcp-major`, a pinned 2.x leg in
  `ci.yml`**. The uncapped `mcp` extra had no defence at all, which is why the bug above shipped. The
  assert reads `importlib.metadata`, not `mcp.__version__`, which the package exposes on neither major.
- **`execution_instructions` on the kit's own interpreters**: `ContainerInterpreter`, the `mock`
  interpreter and `testing.ScriptedInterpreter` each describe their real runtime. The container's is
  DERIVED from its `ContainerConfig` rather than a constant, since `network`, `read_only` and `workdir`
  are operator-configurable and a fixed string would eventually claim a capability is absent when it is
  present: the same defect class as the Pyodide default it replaces, just quieter.

### Changed

- **Floor `dspy>=3.3.1`**, required rather than preferred: `execution_instructions` does not exist in
  3.3.0. 3.3.1 also re-parents `CodeInterpreterError` under `DSPyError`, the hierarchy the
  cancel-is-never-recoverable invariant reads, now pinned by a test asserting `SandboxCancelled` is a
  subclass of neither the recoverable nor the terminal class, nor of the new root.
- **Floor `mcp>=1.8.1`.** `>=1.0` was never runnable: `mcp.client.streamable_http` does not exist at
  1.0.0, so the HTTP transport could not work at the declared floor. 1.8.1 rather than 1.8.0 because a
  floor is only meaningful if the suite passes on it: on 1.8.0 a refused connect takes ~16s against the
  <10s this kit asserts for fail-fast. Still no upper bound, with the two new jobs as the compensating
  control.

### Documentation

- **A new guide section, "Timeouts: what bounds what".** Six bounds on three clocks, and none of them
  bounds a run's wall time on its own. It states the three things that are easy to get wrong:
  `request_timeout_s` is per ATTEMPT and dspy/litellm retry around it, so the run-level wait is a
  multiple; the two 600s defaults are different quantities selected by a model string; and a sandbox turn
  timeout is recoverable while a cancel deliberately is not. It also records that these semantics assume
  non-streaming requests.

## [1.4.0] - 2026-08-27

One new public name, additive and off by default. **MINOR, not PATCH**: adding a public name is a minor
bump by this project's rule. With the field unset every call site behaves exactly as in 1.3.0.

### Added

- **`RLMConfig.request_timeout_s` / `RLM_REQUEST_TIMEOUT`** (seconds): a wall-clock cap on ONE model
  HTTP request ATTEMPT, handed to `dspy.LM(timeout=...)` and from there to litellm. A pass-through
  rather than new machinery.

  **Unset is not "no cap".** With nothing passed, litellm applies its own
  `COMPLETION_HTTP_FALLBACK_SECONDS` of **600 s** per attempt, so this field REPLACES that number
  rather than introducing a bound where there was none, and a consumer whose turns legitimately exceed
  ten minutes must set it UP rather than leave it alone.

  **It also does not bound a run to its own value.** dspy passes `num_retries=3` and litellm's first
  call hands the OpenAI SDK `max_retries=2`, so a dead endpoint is retried and the run-level wait is a
  MULTIPLE of this plus backoff. Size a caller-side budget on the multiple.

  What prompted it: `sandbox_turn_timeout_s` bounded the sandbox side of a turn and the model side was
  not settable at all. Against a self-hosted OpenAI-compatible endpoint one request never came back:
  socket `ESTABLISHED`, both queues empty, the worker asleep in `epoll_wait` for 38 minutes at 0.3% CPU,
  while that endpoint answered unrelated requests in half a second. Stated honestly: 600 s across four
  attempts is about forty minutes, so that observation fits "litellm's own default, retried" at least as
  well as "nothing was watching", and no attempt counter was captured. Either way the consumer could not
  choose the number, and now can.

  When unset the key is ABSENT from the LM kwargs rather than present-and-`None`, since clients differ on
  what an explicit null means. Both roles get it, which matters because `dspy.RLM` fans the sub-LM across
  a thread pool where a wedged request is less visible.

### Documentation

- **`max_tokens` now names the failure consumers keep misdiagnosing.** Its docs covered only the `None`
  case. Running into the DEFAULT presents completely differently: 8192 must hold one turn's
  chain-of-thought AND its structured answer, and a long turn that overruns it is cut off mid-JSON, so
  the run surfaces as `RLMTaskError: Failed to produce a valid '<field>'` caused by `AdapterParseError`.
  That is a truncation, not a model failing a schema, and it is repeatedly diagnosed as the latter
  because the quoted response looks well-formed right up to where it stops. The guide names the symptom
  and how to tell them apart: read the END of the quoted response, where a truncated one has no closing
  brace, and dspy separately logs `LM response was truncated due to exceeding max_tokens=...` at WARNING.
- Also states what raising it costs: an OpenAI-compatible server commonly validates
  `prompt_tokens + max_tokens` against the context window, so a bigger cap removes usable PROMPT budget,
  and an RLM planner's prompt grows every turn. And OpenAI's own reasoning models reject the 8192 default
  outright at `configure()` time (`LMConfigurationError: ... max_tokens >= 16000 or None`), which is why
  16000+ is the right floor for them specifically.

## [1.3.0] - 2026-08-25

Twenty new public names and two new optional extras (`grep`, `gitignore`). No trace-format change;
every existing call site behaves byte-for-byte identically to 1.2.1.

**This batch introduces the kit's first file-mutation, data-loss-capable tools**
(`make_write_file_tool` / `make_edit_file_tool`). Every tool shipped before it was either read-only
against the filesystem or delegated execution and network entirely to a consumer-supplied runner or
fetcher, so a bug in either of these two can destroy content rather than merely return wrong
information.

### Added

The local-filesystem and command surfaces, plus the isolated-subprocess primitive under them.
`rlm_harness/README.md` documents every parameter; this entry keeps the decisions and the bugs.

- **`make_read_file_tool` / `make_grep_files_tool` / `resolve_within_root`**: a bounded directory, no
  shell. Both take `name=` (defaulting to `"read_file"` / `"grep_files"`), because two roots on one
  task would otherwise collide on a duplicate tool name and abort registration for every tool.
  `list_candidate_paths(root)` returns a frozen `CandidatePaths(paths, truncated)`. A new optional
  `gitignore` extra (`pathspec`) gives correct `gitwildmatch` syntax; **root-level `.gitignore` only,
  stated honestly**, with no nested per-directory merging and no global excludes. **`.git` is always
  excluded, unconditionally, by two distinct mechanisms**, so neither one failing opens it.
- **`make_write_file_tool` / `make_edit_file_tool`**: whole-file write and exact-string-anchor
  replacement, both atomic, both over the same bounded root. On success a windowed snippet of the
  result is appended (`show_snippet=`, default **True**), which is how a task can feed the model
  guttered text without ever having considered line numbers.
- **`make_git_clone_tool`**: shallow by default (`default_depth=1`), because the alternative is being
  tricked into cloning an entire history. Auth is a fallback, trying without credentials first.
  **Credential redaction is best-effort and disclosed as such.**
- **`make_extract_archive_tool`** (`tools/archive.py`) plus `atomic_write_stream`.
  `zipfile.extractall()` / `tarfile.extractall()` are not safe by default: an entry can carry an
  absolute path, a `..` traversal, or a tar symlink pointing outside the target. **Two-pass
  extraction, matching the kit's refuse-outright-never-partially-mutate posture**: pass 1 validates
  every entry's metadata only and refuses the whole operation upfront. Password-protected archives are
  refused there. `atomic_write_stream` aborts the moment a running total exceeds `max_bytes`, checked
  after every chunk rather than once at the end.
- **`run_in_subprocess`** (`isolation.py`): a safe isolated-subprocess primitive with `spawn` pinned on
  every platform, since forking a host already running an event loop risks inherited locks and
  half-open sockets. `factory` must be a picklable module-level callable. Timeout escalation is
  `terminate()`, a grace period, then `kill()`, then a final reap; **SIGTERM does not reliably let the
  child's `finally`/`atexit` run unless the child installs a handler.**
- **`verify_quote(source, quote)`** (top level, not `rlm_harness.tools`): verifies a quote appears in a
  source, verbatim or whitespace-normalised. No `regex` extra needed, since the quote is literal text.
- **`refuse_broad_git_history`**: an opt-in `guard` for `make_command_tool`.
- **`atomic_write_text`** promoted to the top level: same-directory temp file, `fsync`, `os.replace`,
  permission preservation.
- **`pointer_to_invocation`** and **`run_isolated`**: the canonical mapping from a served harness's
  pointer back to an invocation, and a small async bridge for a consumer building its own in-process
  delegation transport.
- **`RunUtilization` / `compute_run_utilization` / `compute_utilization_by_run`.**
- **Claude-subscription auto-routing in `configure()`**: a `main_model`/`sub_model` string carrying the
  subscription prefix routes to `ClaudeAgentLM` without the caller constructing it.

### Fixed

Four bugs, each found by a different instrument, which is the part worth keeping.

- **`multiprocessing.Queue.put()` does not pickle synchronously**, found in design review. A background
  feeder thread does, and a pickling failure there is logged and silently dropped, never raised back to
  `put()`'s caller. The child now test-pickles its payload synchronously, in its own code, before ever
  calling `put()`, falling back to a plain-string `RuntimeError`. The parent's `queue.get()` also
  carries its own bounded timeout as a backstop against an out-of-band kill that bypasses this
  primitive's escalation entirely.
- **A Python 3.11-only crash in `make_extract_archive_tool`'s own refusal path, caught by CI's 3.11 job
  while 3.12, 3.13 and a full local run were green.** Pass 1 read each zip entry's `is_dir()` before
  checking its name, and CPython 3.11's `ZipInfo.is_dir()` detects a trailing `/` with `filename[-1]`,
  so an entry with an EMPTY name raised a raw `IndexError` out of the tool instead of the intended
  `Refused:` string. 3.12+ uses `endswith("/")` and returns `False`, which is why exactly one matrix
  cell went red. **Fixed by ORDERING rather than by another entry in the caught-exception tuple**: the
  name is read and refused first, so no name-derived accessor can see a degenerate name. Pinned on
  EVERY version by a stub whose `is_dir()` raises unconditionally, so the ordering cannot regress on a
  developer machine running 3.12+.
- **`max_memory_mb` can starve the relay it needs to report, confirmed on real Linux CI.** An
  aggressively low cap has the child correctly hit `MemoryError` while being too memory-constrained for
  `Queue.put()`'s feeder thread to start, crashing it before anything relays. No fallback is possible,
  since a resource-exhausted process cannot report its own exhaustion through a mechanism that needs
  resources; it degrades to the parent's bounded `queue.get()` timing out, which is the correct
  accepted outcome rather than a bug. Related and platform-shaped: `RLIMIT_AS` bounds virtual address
  space, not physical memory, and **the macOS kernel refuses to lower it from unlimited at all**, so
  `max_memory_mb` is effectively Linux-only. `cpu_time_limit_s` (`RLIMIT_CPU`) enforces correctly on
  every POSIX platform tested, macOS included. Either way it fails loudly.
- **`atomic_write_text` had a real bug, found by its first tool-level consumer one release after it
  shipped**, and **`verify_quote` stripped leading and trailing whitespace off the quote before
  matching**, found by direct exercise rather than by review.

### Known, accepted

- `atomic_write_text`'s guarantee is "no torn file", not "no lost update": two concurrent writers of
  the same path both complete and the last `os.replace` wins.

## [1.2.1] - 2026-08-23

**Fast-failing non-retryable LM errors**: the item 1.2.0 left open. No public surface change, no
trace-format change; `_retry.py` and `_dspy_compat.py` are both private modules.

### Before you upgrade

An LM error dspy itself classifies as non-retryable (`LMAuthError`, `LMBillingError`,
`LMConfigurationError`, `LMUnsupportedModelError`, `LMUnsupportedFeatureError`, `LMUnexpectedError`) now
escapes `RLMTask.arun()`/`run()` **as that original dspy exception**, after exactly one attempt, where it
previously burned the full `max_retries` budget re-running the same doomed trajectory and was then
wrapped in `RLMTaskError`. If you catch `RLMTaskError` expecting it to be the only failure type, add a
matching `except dspy.LMError:` alongside it. The two convey different things: `RLMTaskError` now means
"the model kept producing invalid output", while an `LMError` means "the call to the LM itself was never
going to succeed".

### Why

`run_with_retry` treated every exception the same, so an invalid API key was retried `max_retries` times,
re-sending the identical doomed request, and the wrapping then erased the one piece of information a
caller needs to tell "fix your API key" from "the model can't do this task". dspy 3.3.0 ships the
classification this needed, `dspy.is_retryable_lm_error(exc)`, which 1.2.0's floor bump made writable.

### The one carve-out: `ContextWindowExceededError`

dspy's classification assumes a retry re-sends the *identical* request, which is true for the
provider-level retries it is documented for. It is not true here: `run_with_retry` re-runs the **whole
trajectory**, and a different turn sequence can genuinely produce a shorter prompt that fits on a later
attempt. So `ContextWindowExceededError`, a non-retryable `LMInvalidRequestError` by dspy's own rule, is
excluded from the fast-fail set and keeps retrying. This was the residual question 1.2.0 left contested;
it is resolved rather than left for whoever next reads that note.

### Added

- `_dspy_compat.is_fast_fail_lm_error(exc)`: resolved through the PUBLIC `dspy.is_retryable_lm_error`,
  never the private tuple it is built from. Degrades to `False`, today's pre-1.2.1 behaviour, if the
  installed dspy is missing `LMError` or `is_retryable_lm_error`, so a future rename fails safe rather
  than over-eagerly killing a run that would have succeeded on retry.
- `_retry.py:run_with_retry` gained an `is_fast_fail` predicate alongside the existing `non_retryable`
  type allowlist. A predicate rather than another type tuple, because "is an `LMError`, is NOT
  `ContextWindowExceededError`, and `is_retryable_lm_error` says no" cannot be expressed as a static
  `except (A, B, C):`, and it needs a runtime decision `_retry.py` itself must not know how to make.
  Matched exactly like `non_retryable`: the original exception propagates verbatim, consumes no attempt,
  and is never wrapped. Checked second, since a type match is cheaper. Default `None` never fires.

### Fixed (release pipeline, no package-content change)

- **The first attempt to publish this release failed before reaching PyPI.**
  `pypa/gh-action-pypi-publish` was SHA-pinned to `v1.14.0`, whose bundled twine does not recognise
  `Metadata-Version: 2.5`, which `hatchling>=1.27`'s PEP 639 support emits for every wheel this kit
  builds. The publish job rejected the wheel with `InvalidDistribution` before contacting PyPI. Fixed by
  bumping the pin to `v1.14.2` (twine v7).

## [1.2.0] - 2026-08-07

**Requires `dspy>=3.3.0`.** The 3.2.x compatibility branches are deleted.

### Before you upgrade

If you pin `dspy==3.2.x`, this upgrade will **fail to resolve** at install time. Either unpin dspy (the
kit's documented model is "pin the KIT, not dspy") or stay on `rlm-harness~=1.1.0`. Your Python floor is
unaffected: dspy 3.2.1 and 3.3.0 both require `>=3.10,<3.15`. And dspy 3.3.0 carries FEWER exact pins
than 3.2.1, dropping `asyncer`, `typeguard`, `numpy` and `xxhash`, so for most consumers the bump
relaxes the transitive constraint graph rather than tightening it.

### Why

3.2.x is **strictly worse for users**: it accepts DUPLICATE tool names and silently keeps only one, so
the model is never told the other exists (3.3.x raises); it does not reject a keyword tool name at
construction, which becomes a Deno `SyntaxError` at registration instead, aborting every tool on the
task; and it has no `CodeExecutionError`, so a recoverable REPL error cannot be distinguished from a
terminal one. The kit's own guarantees differed by whichever dspy a consumer happened to resolve.

### What was deleted, and what deliberately was not

Gone: `rlm_accepts_interpreter_kwarg` and the `RLM(interpreter=…)` branch, the `max_iterations` budget
alias, `_RESERVED_TOOL_NAMES`, the `getattr` fallback in `recoverable_interpreter_error`, and the 3.2.x
rationale prose.

**`_dspy_compat` itself stays, and so do its shims** even where each now resolves a single answer. Its
value was never "supports two versions": it is that every dspy fact lives at ONE introspected call site,
so the next rename is a one-line change plus a red test here instead of a silent behaviour change in
someone's rollout. dspy has now renamed in a minor release once, and two of those three renames were
silent. **Do not collapse a shim into its call site just because it currently has one branch.**

### CI

- **New `packaging (fresh install)` job**: builds the wheel, installs it into a clean environment and
  runs a task from it, with dspy PINNED to `uv.lock`'s version, since it runs on `pull_request` and a
  floating dspy would let an upstream release redden a contributor's unrelated PR. That axis was
  genuinely untested: every other job runs from the source tree, so a module missing from the wheel would
  have shipped silently. It is explicitly **not** a substitute for the dspy axis: measured, an offline
  end-to-end run still returns the correct answer while a renamed dspy kwarg silently drops the caller's
  budget cap.
- **`dspy-latest.yml` is now the only dspy axis**, says so in a `::notice::`, and restores real
  two-version coverage by itself the day dspy 3.4 ships.

### Fixed before release

- **`interpreter="mock"` could not run a task**, and the floor bump is what broke it: 3.2.x took the
  interpreter as a constructor kwarg and validated nothing, while 3.3.x `isinstance`-checks it against
  the `@runtime_checkable` `CodeInterpreter` protocol on EVERY forward pass, and `_MockInterpreter` was
  missing `tools` and `start`. Invisible to the suite, because every mock test either stopped at
  `_build_rlm()` or injected a `ScriptedInterpreter`, which overrides the string path. Now implements the
  full surface, with a regression test driving a real forward pass through the STRING `mock` path.

Verified on dspy 3.3.0, which the floor bump makes the only version it runs on.

**Still open, not in this release: fast-failing non-retryable LM errors.** The floor bump makes the
shim writable (`isinstance(exc, dspy.LMError) and not dspy.is_retryable_lm_error(exc)`), but the
residual set is contested: `ContextWindowExceededError` should probably still retry here, because
`run_with_retry` re-runs the whole trajectory and may produce a shorter context that fits. 1.2.1
resolves it.

## [1.1.0] - 2026-08-07

Additive on the API surface: nothing removed, renamed or re-typed, and `rlm-harness/trace/v1` is
untouched. **Two behaviour changes to know about before upgrading:**

- `RecordedToolProvider.replay` now RAISES on a `preview`-only record where it previously returned
  `None`, which affects replaying a trace containing MCP or `read_skill` calls. It is the correct
  posture, since it was silently serving nothing, but it is a change rather than an addition.
- `tools` is no longer annotated `ClassVar`, so if you also declare `tools: ClassVar[...]` on an
  `RLMTask` subclass a type checker will flag "cannot override instance variable with class variable".
  Drop the `ClassVar` on your side; runtime behaviour is unchanged either way.

### `RLMTask(tools=…)`: the kwarg the guide already documented

`tools` was a `ClassVar` only, so the guide's own **runnable** examples raised
`TypeError: RLMTask.__init__() got an unexpected keyword argument 'tools'`. For MCP that was the ONLY
documented attach path, and it cannot be a class-body list because the tools exist only inside the
`with mcp_tools(...)` block.

The override is resolved at BUILD time (`RLMTask.resolved_tools`, also new) rather than assigned in
`__init__`, which is what makes it order-independent: `self.tools = tools` would make the winner depend
on where the subclass calls `super().__init__()`, and assign-after-super, the more idiomatic ordering,
would have silently clobbered the caller's explicit kwarg. `tools=` REPLACES the declaration and never
merges, since merging would make the effective list depend on inheritance depth; `tools=[]` is a
deliberate "no tools", distinct from the `None` default.

### Public REPL-safety rules: `sanitize_tool_name`, `unique_tool_names`, `is_valid_tool_name`, `signature_from_json_schema`

A consumer driving `McpCatalog` gets the server's RAW tool names and schemas and builds its own
`dspy.Tool`s, hitting exactly the defects 1.0.2 fixed inside `mcp.py` with no sanctioned remedy: both
halves were private, and "consumers EXTEND, they don't fork" bars reaching into a `_`-private name.
1.0.2's `assert_repl_safe` detects both and fixed neither.

**Both halves are exported, because either alone is a half-fix**: the NAME rule on its own leaves a
well-named tool whose `**kwargs` wrapper `assert_repl_safe` still rejects. `signature_from_json_schema`
is the SHAPE half, factored out of `mcp.py` so there is one derivation. `unique_tool_names` gained
`taken=` for progressive loading, since servers load one at a time and server B's names must avoid
server A's.

What is frozen is the PROPERTIES, the fixpoint, validity and non-collision, **not** the literal output
strings. The reserved set is read from the INSTALLED dspy, so a sanitised name can differ across dspy
versions under an unchanged rlm-harness; do not persist these as long-lived keys.

### `assert_task_repl_safe`

`assert_repl_safe` checks ONE tool. Three of dspy's construction-time rules are properties of the whole
task and each aborts registration for EVERY tool: duplicate tool names, an input field colliding with a
tool name or a reserved sandbox name, and an output field dspy's `Prediction` already owns. Prefer
passing an INSTANCE, since runtime-assembled tools exist only there and those are the sets these rules
bite on. The signature parser mirrors dspy's own two lines rather than calling `dspy.Signature`, which
resolves the output type off the call stack and raises `Unknown name` for a dynamically-built model.

### Fixes

- **`replay.py` served `None` for three of the four shipped tool families.** It read only `result`,
  while MCP and `read_skill` record under `preview`, `web_search` under `results`, and the
  `make_model_tool` convention under `raw`; `dataset.py` already read the fallback, so two readers of
  the same trace disagreed. Now reads `raw → result → results`. `preview` is deliberately excluded
  because it is a TRUNCATED head, so serving it would hand a replay silently-wrong bytes; a
  `preview`-only record raises the same loud `LookupError` the class already uses for drift.
- **`export_actions` dropped `repl_name`**, carried through now, conditionally, so non-MCP records stay
  byte-identical.
- **`mcp.py` could ship a tool its own guard rejects.** The signature stamping was skipped for a
  schema-less tool, leaving the `**kwargs` proxy while the comment above it claimed otherwise. Now
  unconditional. The remaining `**kwargs` case, a property named `from` or `db.query` that cannot be an
  `inspect.Parameter`, is knowingly degraded and records why: sanitising the property name is not an
  option, since the proxy forwards it to the server as a JSON key.

### CI

- **`.github/workflows/dspy-latest.yml`** runs the suite against the NEWEST published dspy, on a weekly
  cron plus `workflow_dispatch` plus push-to-main, never on a PR. This is the job that would have caught
  1.0.1: `ci.yml` resolves dspy from `uv.lock`, so it tests a version nobody installing from PyPI
  necessarily gets, and the whole suite stayed green while the kit was completely unrunnable on a fresh
  install. No `continue-on-error`, which would make the run conclude `success` so a failed scheduled run
  notifies nobody. The newest version is resolved from PyPI at run time and then **asserted** after
  install, because a bare `--with dspy` silently resolves back to the locked version and the job would
  be decorative.

Verified on **both dspy 3.2.1 and 3.3.0**.

## [1.0.2] - 2026-08-06

**Four shipped tool-naming defects.** dspy validates a tool's NAME when `RLM(...)` is constructed: it
must be a Python identifier, must not be a keyword, and must be unique across the task, and a failure
aborts registration for **every** tool, so one bad name silently takes the rest down with it. Four
factories derived a name from data the kit does not control, and all four were broken. No public surface
change, no trace-format break; drop-in.

- **`mcp.py`, the worst of the four.** The external server's own tool name went straight to dspy, and
  hyphens and dots are the MCP naming *norm*: `ValueError: Invalid tool name 'get-weather'`, taking every
  other tool from that server with it. Three identities are now kept separate: `mcp_tool.name` stays the
  WIRE name, `prefix + name` stays the TRACE identity, and only the REPL-facing name is sanitised. Names
  are resolved in ONE pass over the server's full tool list, because uniqueness is a property of the set:
  `get-weather` and `get.weather` both clean to `get_weather`.
- **`sub_lm.py:model_as_tool`** built `f"query_{model_id}"`, so a real id gave
  `query_openai/gpt-4o-mini`, refused outright, and the tool could never be registered.
  `tests/test_repl_safety.py` had masked this by passing `name="m"`.
- **`tools/model.py` + `tools/harness.py`** both returned a closure literally named `call`. Using the two
  together, which the kit's own invariant describes as the expected pattern, registered `['call']` on
  dspy 3.2.x, **silently dropping one tool with no error**, and raised `Duplicate tool name` on 3.3.x.
  Now `call_model` and `call_harness`, the only model-visible rename in the release.
- **`tools/validation.py:make_schema_validator`** built `f"validate_{model.__name__}"`, and a
  `pydantic.create_model("bad-name")` carried the hyphen through. Dynamic output models are exactly what
  `RLMTask.output_model` exists for, so this is reachable.

Added:

- `rlm_harness/_toolname.py` (private): one derivation for all four sites. `sanitize_tool_name`
  guarantees a **fixpoint**, an already-valid name returned unchanged, *including a non-ASCII one*. That
  is the property that matters and the one an obvious `re.sub(r"[^A-Za-z0-9_]", "_", …)` silently
  violates: `str.isidentifier()` accepts non-ASCII letters and so does dspy, so `日本語ツール` and
  `café_search` are valid names that work today and that a character-class sanitiser would rewrite, an
  all-CJK name collapsing to a bare `_`. Character validity is tested with `str.isidentifier()` itself.
  `unique_tool_names` reserves every already-valid name *first*, so a sanitised name can never displace
  one that was already fine.
- `_dspy_compat.reserved_tool_names()`: dspy's reserved sandbox names, probed newest-first and
  **unioned** with a hardcoded floor. Union rather than either-or, so a stale fallback may only
  over-reject, loud and local, rather than under-reject, silent here and a dspy `ValueError` in a
  consumer's rollout.
- `testing.assert_repl_safe` now also checks the NAME, resolving it the way dspy does:
  `getattr(tool, "name", …)` before `func.__name__`. `dspy.Tool(f, name=…)` overrides the function's name
  and dspy validates the *override*, so checking `__name__` alone would pass a tool dspy refuses. Not
  hypothetical: an earlier draft of the `mcp.py` fix sanitised `__name__` only and was a placebo.
- `tool_call` payloads gain an **optional** `repl_name`, emitted only when sanitising changed the name.
  It is needed because the mapping is otherwise unrecoverable offline: the sanitised name depends on the
  server's whole tool list at run time, which never enters the trace. Read it as
  `payload.get("repl_name") or payload["tool"]`.

Verified on **both dspy 3.2.1 and 3.3.0**.

## [1.0.1] - 2026-08-06

**Compatibility fix: the kit did not run at all on `dspy` 3.3.0.** No public surface change, no
trace-format change, so this is a drop-in upgrade for every consumer.

The kit declares `dspy>=3.2.1` and consumers pin the KIT, not dspy. dspy 3.3.0 renamed three things at
once, so any consumer resolving dspy freshly got a kit broken in one loud way and two silent ones:

- **`RLM(interpreter=…)` moved** to the first positional argument of `forward()`/`aforward()`. Every run
  raised `TypeError` before the first LM call, including the default `pyodide` path, since the kit always
  constructs its own sandbox. Total failure, at least loud.
- **`max_iterations` → `max_iters`.** The old best-effort `try` around the budget kwargs was
  all-or-nothing, so one renamed kwarg made dspy reject the call and the fallback dropped **all three**
  caps back to dspy's own defaults. Silent: runs simply ran to a budget nobody configured.
- **`CodeInterpreterError` stopped being the recoverable interpreter error.** 3.3.0 added
  `CodeExecutionError` for that role and made the base class TERMINAL, inverting the meaning of every
  `raise CodeInterpreterError` in the kit. A `sandbox_turn_timeout_s` firing, a safety net whose entire
  point is to hand the model another turn, became a run-ending failure, and in the `container` interpreter
  so did **any exception the model's own code raised in the sandbox**, the most ordinary event in a REPL
  loop. Silent, and only visible under load.

Fixed by resolving each difference through a new private `rlm_harness/_dspy_compat.py` (introspection
plus `lru_cache`, dspy-free at module top), so one build works on 3.2.x and 3.3.x. `task.py:_build_rlm`
picks the interpreter seam and maps the budget caps onto the accepted names, with the `except TypeError`
fallback surviving as a backstop that now `logger.warning`s because it is lossy. `sandbox.py`'s turn
timeout raises `_dspy_compat.recoverable_interpreter_error()` instead of a hardcoded class, while
`SandboxCancelled` is unchanged and still stands outside dspy's hierarchy entirely, which is what keeps
it non-recoverable across the rename. `container_interpreter.py`'s three execute-path raises that were
always meant to be recoverable now use the resolved class, while setup, health and protocol failures keep
the base class and are terminal by intent. `testing.py:ScriptedInterpreter` gained a no-op `start()`,
since from 3.3.0 `CodeInterpreter` is a `@runtime_checkable` Protocol checked before every forward pass.

`tests/test_dspy_compat.py` (new) asserts the shim's contract against whichever dspy is installed, so the
next rename lands as a red test here rather than in a consumer's rollout, and
`tests/test_integration_dspy.py` stopped asserting on dspy internals. Verified on **both dspy 3.2.1
and 3.3.0**.

## [1.0.0] - 2026-08-04

**The first published release.** Nothing was released before it: no tags, no GitHub releases, no PyPI
distribution. The `0.1.0` / `0.2.0` numbers that appeared in `pyproject.toml` and in consumers'
lockfiles never corresponded to a published version, so they are folded into this entry rather than
kept as a fictional release history.

1.0.0 is a promise about the surface, not a claim that development is finished. `__init__.__all__`,
the `rlm-harness/trace/v1` wire format and `RLMTask`'s declaration fields are frozen under
[SemVer](https://semver.org/) and pinned by `tests/test_contract.py`: additions ship in a minor
release, while a rename or removal ships with an alias and a `DeprecationWarning` first and waits for
the next major. **That ends the pre-1.0 habit of hard-renaming and updating consumers in lockstep**,
of which `make_middleware_lm` → `intercept_sub_lm` is the recorded case. The trace format carries its
own version and evolves additive-only within v1. A `_`-prefixed name or module internal is outside the
promise.

### Renamed before first publish: `rlm-kit` → `rlm-harness`

PyPI refused `rlm-kit`: it normalises to the same form as the existing, actively-maintained
[`rlmkit`](https://pypi.org/project/rlmkit/), a state-machine framework for recursive LLM agents. Two
packages one separator apart, both about recursive LM agents, is a genuine confusion surface. Rather
than publish under a name differing from the repository, all three public identities moved together:
the PyPI distribution, the GitHub repository and the import name are `rlm-harness` / `rlm_harness`.

**The trace schema identity moved with it: `rlm-kit/trace/v1` → `rlm-harness/trace/v1`, and the `v1`
is deliberately unchanged.** The shape is byte-identical and only the vendor tag differs, and every
reader in this kit and in all nine consumers keys off `type`, never off `schema`, verified by audit
before the change. A trace written before the rename is still readable by every exporter and by
`replay`. **This is a one-time, pre-publication change made while the format had exactly zero external
readers, and it is not a precedent**: `SCHEMA` is frozen from 1.0.0 onward and a real breaking change
is still a `v2` with a migration. Environment variables were already `RLM_*` and are untouched.

### Added

The surface at 1.0.0, grouped. `rlm_harness/README.md` is the reference for all of it; only the
decisions that are not readable off the API are spelled out here.

- **The harness core.** `RLMTask` as a declaration (`signature`, `output_field`, `output_model`,
  `instructions`, `tools`) with retry, validation, sandbox selection, budget caps and observability
  inherited. `configure(cfg, main_lm=…, sub_lm=…)` plus `get_config` / `get_sub_lm` as the public
  injection seam and accessors. The 8192 `max_tokens` default is a measured floor rather than a guess:
  16 calls at a 16384 cap produced 0 empty completions and 0 length-truncations, against an empty one at
  a 1000 cap, read off each call's `finish_reason`, token counts and `reasoning_len`.
- **The sandbox.** The default `pyodide`/`deno` interpreter, the refused `local` one, and an opt-in
  `interpreter="container"` that runs the REPL inside an isolated Docker container so model code can
  spawn subprocesses. A per-turn execution budget and a real cancellation seam, whose two outcomes
  must never be conflated: a timeout raises dspy's RECOVERABLE interpreter error, a cancel raises
  `SandboxCancelled`, which is deliberately outside dspy's hierarchy so it cannot be retried into
  silence. JSON-literal REPL aliases (`true`/`false`/`null`) because a model writes them.
- **Tracing and datasets.** `TraceRecorder` writing `trace/v1` JSONL, with `record_tool_call` as the
  single emission point, `payload_cause` as its read-side mirror, the `EVENT_*` constants exported,
  live per-turn `main_step` timestamps, an `on_event=` observer, and a failed run recording its
  trajectory too. `replay.reconstruct`, plus `export_sft_turns` / `export_actions` / `run_label_bundle`,
  every one of them reward-free with a `reward=` hook the trainer fills.
- **The sub-LM seat.** `intercept_sub_lm` for deterministic validate/post-process only, with
  `recorder_scope` + `bind_recorder_to_sub_lm` so a batched escalation across dspy's thread pool is
  still recorded, and the escalation INPUT captured on the event.
- **Tools.** `make_model_tool` (with a circuit breaker), `make_fetch_tool` and `make_web_search_tool`
  behind an SSRF guard that includes the resolved-IP check `resolved_host_is_safe` for the direct-fetch
  pattern, `make_command_tool` over a consumer-supplied isolated runner, `make_json_schema_validator`,
  and `ModelToolResult.cause` / `.validator_ran`, because `ok=False` has three causes and they needed
  names. What made that concrete: `rejections` counted every `ok is False` while `circuit_breaks`
  counted the breaks separately, and a break carries `ok=False` too, so one real trace reported
  `calls=3, breaks=7, rejections=10`.
- **Knowledge, not execution.** `load_skills_as_tools` over the Agent-Skills convention, progressive
  disclosure via `list_skills` → `read_skill`, which returns markdown TEXT and never runs a bundled
  script. `read_skill` records a content `preview`.
- **MCP, client-only and sync-bridged.** `mcp_tools`, `McpConnection`, `McpCatalog`, `result_text`.
  The SDK is async and RLM tools must be sync, so the session runs on a dedicated background loop and
  each call bridges one request.
- **Harness delegation, both sides.** `make_harness_tool` as the client and `serve_harness` (plus
  `python -m rlm_harness.harness_serve`) as its server-side mirror, with `bundle_artifact` /
  `parse_artifact_bundle` as the multi-file convention. Trajectory separation is load-bearing: the
  parent records one leaf `tool_call` and a child link, the child owns its own trace.
- **Testing the forward path offline.** `rlm_harness.testing` with `ScriptedInterpreter` and
  `scripted_lm`, plus `assert_repl_safe(tool)` to enforce the "REPL tools expose explicit params"
  invariant, which no amount of care enforces by itself.
- **Reward-free rubric primitives** (`rlm_harness.rubric`) and a GEPA skeleton (`optimize.py`), metric
  templates only.
- **`ClaudeAgentLM`** (`rlm-harness[subscription]`): run the kit on a Claude Pro/Max subscription with
  no API key, through the existing `configure(main_lm=…, sub_lm=…)` seam.

### Fixed

- **`discovery="inject"` pointed `read_skill` at a `list_skills` tool it never registers.**
- **`mcp._make_tool` collapsed every MCP tool's parameters into a single `kwargs`**, because dspy builds
  the in-sandbox proxy from `inspect.signature`, not from `dspy.Tool.args`. It now stamps
  `call.__signature__` from the server's JSON Schema.
- **The co-dev editable overlay shadowed a consumer's namespace `tests/`.**
- **litellm's "Unclosed connector" warning**, and a retry log that flooded the terminal with a
  degenerate LM completion.

### Changed and hardened, surfaced by dogfooding nine downstream consumers

- **`RLMConfig.max_retries` now defaults to `1`, was `3`**: no whole-RLM retry by default, since an
  attempt re-runs the entire trajectory.
- **`McpConnection.close` reaps a WEDGED connect** via a two-phase close, and `McpCatalog(connect="lazy")`
  defers.
- **`export_actions` reads a tool's output through a `raw → result → results → preview` fallback.**
- **`configure()` tolerates a non-owner thread or task.**
- **The extension contract is documented AND guarded.** A consumer extends three ways and only these:
  subclass `RLMTask`, add a tool the base/wrap way, and read results through the trace and exporters.
  It never forks the harness or re-implements tracing. The README carries a single, clearly-delimited
  "Built with rlm-harness" adopters section; everything else stays vendor-neutral.
- **Four prompt and rollout conventions promoted from consumers**: the sub-LM escalation convention,
  run-config-in-`run_start`-meta, the judgement-only SUBMIT recipe, and grounded completeness. All four
  improve rollout QUALITY, which is in scope; none of them is reward.
