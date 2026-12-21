# Running the examples

Run these commands from the root of a source checkout. The examples use the local
`rlm_harness` package. All except `harness_serve` run a real model and need a sandbox.
For the default Pyodide sandbox, install Deno 2 on PATH or add
`--with 'dspy[deno]'` after `uv run`. See the [Deno version checks](../docs/VERIFY.md).

## Try a subscription

Read [community routes, terms and credit risks](../rlm_harness/community/README.md)
before using a personal plan. A small task still consumes usage. Each of these examples
sets both roles in code, allows three planner iterations and one subcall, validates a
`Summary` with `title` and `gist`, and writes a separate run ID to `traces/<module>.jsonl`.
These limits do not cap billing or guarantee a single provider request.

| Example | Setup | Run |
|---|---|---|
| [Codex](codex_lm.py) | Install the Codex CLI on PATH and sign in with ChatGPT using `codex login`. Choose an ID available on your plan. | `CODEX_MODEL=gpt-6.3-astra uv run python -m examples.codex_lm` |
| [Antigravity](antigravity_lm.py) | Sign in with `agy`. Replace the ID with one listed by `agy models`. | `AGY_MODEL="replace-with-your-id" uv run python -m examples.antigravity_lm` |
| [Claude Agent SDK](claude_agent_lm.py) | Log in with Claude Code and unset `ANTHROPIC_API_KEY`. The demo uses Sonnet and Haiku. | `uv run --extra subscription python -m examples.claude_agent_lm` |

`CODEX_MODEL` and `AGY_MODEL` take **bare IDs**. These three demos construct `RLMConfig`
directly. Use the next section to try settings from `RLMConfig.from_env()`.

## Configure the roles from the environment

For example, to run the general summary task on Codex in a POSIX shell, set both roles
explicitly. This also overrides a pre-existing `SUB_AI_MODEL_NAME` that could route
subcalls to a paid API.

```sh
export RLM_MAIN_MODEL=codex/gpt-6.3-astra
export RLM_SUB_MODEL="$RLM_MAIN_MODEL"
export RLM_MAX_ITERATIONS=3 RLM_MAX_LLM_CALLS=1
uv run python -m examples.mini_run
```

Set the same variables with `$env:NAME = "value"` in PowerShell. To change providers,
use [a registered prefix](../rlm_harness/community/README.md#how-routing-works)
or a regular DSPy model and its API credentials. Add `--extra subscription` to
`uv run` whenever either role uses Claude Agent SDK. Check the
[environment variable table](../rlm_harness/community/README.md#environment-variables)
before relying on an HTTP timeout or token limit. Larger tasks may need more iterations.

| Run | What to check |
|---|---|
| [`uv run python -m examples.mini_run`](mini_run.py) | Print a typed answer, trace counts and an export for just this run. |
| [`uv run python -m examples.harness_run`](harness_run.py) | Read the bundled log-tail note. To use your own trusted notes, set `SKILLS_DIR` and `RESEARCH_TOPIC`. |
| [`uv run python -m examples.harness_local_run`](harness_local_run.py) | Delegate to a trusted child in the same process and print its trace path. |
| [`uv run python -m examples.large_text_run`](large_text_run.py) | Use the default sandbox to look for the rollback near the end of a staged log. |
| [`uv run python -m examples.memory_run`](memory_run.py) | A second task consolidates the run. Use an example-only `RLM_MEMORY_DIR` to keep the SQLite store and trace together. Cleanup selects only new writes. |
| [`uv run python -m examples.command_runner`](command_runner.py) | Requires Docker and `docker pull python:3.11-slim`. The model can read the current directory through a read-only mount. Only use a checkout safe to share. |

## Try the server without a model

```sh
echo "some long context" | uv run python -m examples.harness_serve
```

[The server](harness_serve.py) reads stdin, uses a stand-in child and prints one JSON
pointer. Pass a directory after the module name to change where its work directories go.
For the offline smoke tests of all entry points, run
`uv run --group dev python -m pytest -q tests/test_examples.py`.
