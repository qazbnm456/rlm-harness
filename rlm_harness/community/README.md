# Community routes: models on a vendor's consumer sign-in

**Read this before you rely on any route below. Each one runs a role on a vendor's consumer plan (a subscription you sign in to) through that vendor's own CLI or SDK, not through its API with a key. The table dates our review of each route. A route can stop working at any time. A vendor can change its terms, or how it enforces them, at any time, and a breach can get the account suspended. This kit is not affiliated with any vendor, makes no promise that a route stays usable, and does not interpret anyone's terms: the table quotes what each vendor has said, and whether your workload fits your plan is for you to check.**

The same risk applies to dspy's own sign-in providers (`claude-code:`, `openai-codex:`, `xai:`), which the guide covers under [Subscription logins](../README.md#subscription-logins-this-kits-adapters-and-dspys-own-providers). The table lists only the routes this kit ships.

## Routes

| Prefix | Class | Vendor permission | What the vendor says | Enforcement reports |
|---|---|---|---|---|
| `claude-agent-sdk/` | `ClaudeAgentLM` | explicit | Anthropic's support article [Use the Claude Agent SDK with your Claude plan](https://support.claude.com/en/articles/15036540-use-the-claude-agent-sdk-with-your-claude-plan), update of 2026-10-07: "when you're signed in with your Claude plan, the Claude Agent SDK and `claude -p` still draw from your subscription limits". An update of 2026-06-15 paused a previously announced change to that usage. Read 2026-11-14. | None known for the Agent SDK path. |
| `agy/` | `AntigravityLM` | not explicit | **Google's FAQ says that wrapping `agy` inside third-party coding agents or applications is not supported under consumer plans. To use Gemini from this kit within Google's terms, use a Google AI Studio API key with the `gemini/` prefix instead.** Google's [Headless mode](https://antigravity.google/docs/cli/headless/) page: "Use it whenever you need the agent’s output in a program instead of a terminal UI." Its [FAQ](https://antigravity.google/docs/faq), under "Can I use Antigravity CLI headless mode in third-party coding agents or automate account switching?": "Antigravity CLI headless mode (`agy -p`) is intended for direct scripting and CI workflows. Wrapping `agy` inside third-party coding agents or applications, or automating account rotation, is not supported under consumer plans." Item 6 of the [Google Antigravity Additional Terms of Service](https://antigravity.google/terms): "You must not abuse, harm, interfere with, or disrupt the Service. This includes, but is not limited to, using the Service in connection with products not provided by us. Using third party software, tools, or services to access the Service (e.g. using OpenClaw with Antigravity OAuth) is a breach of this Agreement. Such actions may be grounds for suspension or termination of your Antigravity and/or Gemini CLI accounts." None of the three pages shows a date. Read 2026-11-14. | None known with a stated cause for the `agy` print-mode path. Item 6's own example, OpenClaw reaching Antigravity through its OAuth, led to suspensions in February 2026 ([a forum thread](https://discuss.ai.google.dev/t/account-restricted-without-warning-google-ai-ultra-oauth-via-openclaw/122778)). |
| `codex/` | `CodexLM` | not explicit | OpenAI [recommends App Server](https://openai.com/index/unlocking-the-codex-harness/) for integrations (“we’d recommend that clients use Codex App Server to integrate with Codex”). Its [authentication guide](https://learn.chatgpt.com/docs/auth) lists “Sign in with ChatGPT for subscription access”. The individual [Terms of Use](https://openai.com/policies/terms-of-use/) also prohibit “Automatically or programmatically extract data or Output (defined below).” See [Codex scope and costs](#codex-scope-and-costs) below. Read 2026-12-21. | No verified suspension specific to this local App Server path found in this review. OpenAI reserves the right to suspend or terminate access for a breach. |

"Explicit" means the vendor has said in writing that this use of a plan is allowed. "Not explicit" means it has not, or that its terms read against it. A route marked not explicit logs one warning per process the first time it is built.

## Codex scope and costs

**Check your own agreement before use.** OpenAI documents embedding [the Codex harness](https://developers.openai.com/blog/codex-as-a-platform) and separately offers [Sign in with ChatGPT for eligible apps](https://developers.openai.com/siwc/quickstart). That latter integration has its [own authorization flow for App Server](https://developers.openai.com/siwc/token-sharing-open-source/codex-app-server). This adapter uses the local CLI's existing ChatGPT login. We found no written permission specifically covering automated recursive completions on that login, so construction warns once per process.

Use this route locally for your own tasks. The downstream operator is responsible for checking the [terms](https://openai.com/policies/terms-of-use/), [service terms](https://openai.com/policies/service-terms/), data handling and costs. Do not share an account, resell access, work around limits or use output to develop a competing model. Review restrictions on automated extraction before running batch jobs or exporting traces for training. The kit's ability to record and export a trajectory grants no rights to reuse its contents.

**Credit balance warning.** OpenAI's [rate card](https://help.openai.com/en/articles/12642688-chatgpt-rate-card-for-plus-pro-and-business) says “Codex can automatically use credits you already have.” Turning off automatic reload prevents automatic purchases but leaves existing credits spendable. Check ChatGPT **Settings → Usage** before running. The [plan guide](https://help.openai.com/en/articles/11369540-using-codex-with-your-chatgpt-plan) describes shared limits and separately billed workspaces.

- Each call requires a personal ChatGPT subscription, positive confirmation of included usage and, by default, confirmation of no spendable credits. Missing confirmation stops the call. The route never purchases credits, requests a paid reset, switches accounts or falls back to an API key.
- Only if you accept automatic credit use, passing `allow_credit_balance=True` **on the constructor** allows a positive or unknown balance. It still requires included usage. Prefix routing always uses the stricter default.
- Checks are snapshots. Another client or a long turn can exhaust the allowance. The adapter cannot reserve quota, change account settings, prevent server-side retries or guarantee a zero bill. A local timeout cannot undo usage. Keep this route off unattended evaluations.

## How routing works

`configure()` reads `rlm_harness.community.ROUTES`. When `RLM_MAIN_MODEL` or `RLM_SUB_MODEL` starts with a route's prefix, that role is built by the route's class from the rest of the string, so `RLM_MAIN_MODEL=claude-agent-sdk/claude-sonnet-5` builds `ClaudeAgentLM("claude-sonnet-5")`. A role you pass yourself (`configure(main_lm=...)`) is never routed. A route's module is imported only when a model string names its prefix.

Every route's class takes `timeout_s=`, an end-to-end deadline for one call that includes time spent waiting for one of its concurrency slots. `request_timeout_s` does not reach it, and `configure()` says so when you set both.

## Environment variables

`configure()` with no config reads `RLMConfig.from_env()`. Routing is per role. On a mixed
run, HTTP settings still reach the ordinary DSPy role. An explicitly supplied LM keeps its
own settings. Environment values are parsed before routing, so malformed JSON can stop
startup even on a role that would ignore valid kwargs.

| Setting | Effect on an auto-routed community role |
|---|---|
| `RLM_MAIN_MODEL`, `RLM_SUB_MODEL` | Select the adapter and model ID. The fallbacks are `AI_MODEL_NAME` and `SUB_AI_MODEL_NAME`. Sub follows main only when both sub names are unset. |
| `RLM_REQUEST_TIMEOUT` | Ignored with a warning. This limits a single HTTP attempt. Each community adapter defaults to 600 seconds per call including queue time. |
| `RLM_API_KEY`, `RLM_BASE_URL`, `RLM_ENDPOINT_DIALECT` | Never passed to the adapter constructor. The vendor CLI uses its own login and configuration. Check its billing settings separately. |
| `RLM_MAX_TOKENS`, `RLM_LM_CACHE` | Neither reaches the adapter. Auto-routing imposes no generation cap and leaves DSPy's LM cache off. |
| `RLM_MAIN_LM_KWARGS`, `RLM_SUB_LM_KWARGS` | Nonempty kwargs for this role produce a warning and are ignored. They cannot change the deadline or enable credit use. |
| `RLM_SANDBOX_TURN_TIMEOUT` | Applies to a Pyodide/Deno execution, including time spent on host tools and subcalls. It does not limit a planner request. `RLM_CONTAINER_TIMEOUT` is specific to container sandbox compute. |
| `RLM_MAX_ITERATIONS`, `RLM_MAX_LLM_CALLS`, `RLM_MAX_OUTPUT_CHARS`, `RLM_MAX_RETRIES` | Still control the RLM loop, subcall count, REPL output and task attempts. None sets a spending limit. |
| `RLM_ADAPTER`, `RLM_NATIVE_REASONING`, `RLM_DISABLE_HISTORY`, `RLM_OBSERVE` | Configure DSPy formatting, history or instrumentation. These do not select CLI reasoning effort or change the vendor's retention policy. |

To change the call deadline on both roles, inject the adapter into both. Changing just
one leaves the other role on its own route and deadline.

```python
from rlm_harness import RLMConfig, configure
from rlm_harness.community import CodexLM

lm = CodexLM("gpt-6.3-astra", timeout_s=180)
configure(RLMConfig(main_model=lm.model, sub_model=lm.model), main_lm=lm, sub_lm=lm)
```

The [examples](../../examples/README.md) distinguish this direct configuration from
`examples.mini_run`, which reads the environment. `RLM_TRACE_METRICS` is read by
`TraceRecorder` independently of how the model was configured.

## Status and versioning

`ClaudeAgentLM` and `SUBSCRIPTION_PREFIX` are also exported from `rlm_harness` and are covered by the kit's SemVer promise. Every other route is exported from `rlm_harness.community` only and is outside that promise: if its vendor objects or starts enforcing, the route can be withdrawn in a minor release, with a CHANGELOG entry, and its prefix then raises an error that says why.

## Adding a route

For kit contributors. A consumer who wants a sign-in this kit does not ship builds the LM and passes it to `configure(main_lm=...)`, which takes any `dspy.LM`.

1. Put the adapter in `rlm_harness/community/<name>.py`. Its class subclasses `dspy.LM`, takes `timeout_s=` as above, calls `rlm_harness.community._note_constructed("<ClassName>")` in its constructor, and reads its own prefix with `_route("<ClassName>").prefix` rather than repeating the literal.
2. Add one `Route` to `ROUTES`: the prefix (ending in `/`, and not the name of a provider litellm routes by API key), the module and class, an example model id for the bare-prefix error, and `vendor_permission`.
3. Add a row to the table above. Quote what the vendor says, with a link and the date you read it, and set the permission from that quote: explicit only when the vendor allows this use in writing. List any enforcement reports you found. Do not paraphrase a vendor's terms into a verdict.
4. Export the class from `rlm_harness.community` only (its lazy `__getattr__` already does this for every route). Do not add it to `rlm_harness.__all__`.
5. `tests/test_community.py` must pass. It checks the class, its `timeout_s`, the prefix against other routes and litellm's providers, and that this table has one dated, linked row for the prefix.

When a vendor's position changes, update the row and its date, and the permission with it.
