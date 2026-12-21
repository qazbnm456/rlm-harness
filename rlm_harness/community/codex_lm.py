"""A text completion through the local Codex app-server and its own ChatGPT login.

The protocol contract and a way to check it on a new CLI are in docs/VERIFY.md. In particular,
an older server can silently ignore isolatedDynamicTools. Never send turn/start until the server
confirms isolation. The terms and the limits of the billing check are in community/README.md.
"""

from __future__ import annotations

import concurrent.futures
import json
import logging
import os
import shutil
import subprocess
import tempfile
import threading
from collections import deque
from typing import Any

import dspy

from .. import __version__
from . import _note_constructed, _route, _validate_timeout
from ._cli import _CliCall, _kill, _request_to_prompts, _schema_of, _start_options

logger = logging.getLogger(__name__)

CODEX_PREFIX = _route("CodexLM").prefix

# Keep the local login, keyring and system network settings. Build this anew at spawn time.
# In particular, no OPENAI_*, CODEX_API_KEY, RLM_* or endpoint overrides from the parent.
_ENV_KEYS = {
    "PATH", "HOME", "USER", "LOGNAME", "USERPROFILE", "HOMEDRIVE", "HOMEPATH", "APPDATA", "LOCALAPPDATA",
    "SYSTEMROOT", "WINDIR", "COMSPEC", "PATHEXT", "TMP", "TEMP", "TMPDIR", "LANG", "LC_ALL", "LC_CTYPE",
    "CODEX_HOME", "XDG_CONFIG_HOME", "XDG_DATA_HOME", "XDG_RUNTIME_DIR", "DBUS_SESSION_BUS_ADDRESS",
    "HTTPS_PROXY", "HTTP_PROXY", "ALL_PROXY", "NO_PROXY", "SSL_CERT_FILE", "SSL_CERT_DIR",
}


def _resolve_executable(executable: str | os.PathLike[str] | None) -> str:
    name = os.fspath(executable) if executable is not None else "codex"
    found = shutil.which(name)
    if not found:
        raise FileNotFoundError(
            f"CodexLM could not find {name!r}. Install the Codex CLI on PATH or pass executable=, "
            "then run `codex login` and choose ChatGPT."
        )
    return os.path.abspath(found)


class _Session:
    """One stdio connection, one outstanding request at a time. Never log raw protocol data.

    Config, account details, prompts and arbitrary server error text can all be sensitive.
    """

    def __init__(self, proc: subprocess.Popen) -> None:
        self._proc = proc
        self._id = 0

    def _send(self, message: dict) -> None:
        self._proc.stdin.write(json.dumps(message, ensure_ascii=False).encode("utf-8") + b"\n")
        self._proc.stdin.flush()

    def _read(self) -> dict:
        line = self._proc.stdout.readline()
        if not line:
            raise RuntimeError("Codex app-server closed stdout before completing the request")
        try:
            message = json.loads(line)
        except ValueError:
            raise RuntimeError("Invalid JSON from Codex app-server") from None
        if not isinstance(message, dict):
            raise TypeError("Invalid Codex app-server message")
        if "method" in message and "id" in message:
            # The client never answers tool calls, auth challenges or approval requests.
            raise RuntimeError("Unexpected server request from Codex during a tool-free completion")
        return message

    def rpc(self, method: str, *, pending: deque[dict] | None = None, **params: Any) -> dict:
        self._id += 1
        self._send({"id": self._id, "method": method, "params": params})
        while True:
            message = self._read()
            if "id" not in message:
                if pending is not None:
                    pending.append(message)
                continue
            if message["id"] != self._id or "error" in message or not isinstance(message.get("result"), dict):
                raise RuntimeError(f"Codex {method} failed. Check the CLI version, configuration and login.")
            return message["result"]

    def initialize(self) -> None:
        self.rpc(
            "initialize",
            clientInfo={"name": "rlm_harness", "title": "rlm-harness", "version": __version__},
            capabilities={"experimentalApi": True},
        )
        self._send({"method": "initialized"})

    def check_access(self, *, allow_credit_balance: bool = False) -> None:
        # The built-in provider can be redirected by config.toml even with no API key in env.
        cfg = self.rpc("config/read", includeLayers=False).get("config") or {}
        if (
            cfg.get("model_provider") != "openai"
            or "openai" in (cfg.get("model_providers") or {})
            or cfg.get("openai_base_url")
            or (cfg.get("chatgpt_base_url") or "").rstrip("/") != "https://chatgpt.com/backend-api"
        ):
            raise RuntimeError("CodexLM requires the built-in OpenAI provider without endpoint overrides")
        auth = self.rpc("account/read", refreshToken=False)
        account = auth.get("account") or {}
        if auth.get("requiresOpenaiAuth") is not True or account.get("type") != "chatgpt":
            raise RuntimeError("CodexLM requires a ChatGPT login. Run `codex login` and choose ChatGPT.")
        if account.get("planType") not in ("go", "plus", "pro", "prolite", "promax"):
            raise RuntimeError("CodexLM requires a personal ChatGPT subscription with included usage")

        # A positive answer is a snapshot, never a reservation. Do not infer permission from
        # reset times, a credit balance or a percentage on clients missing this field.
        usage = self.rpc("account/rateLimits/read", excludeResetCreditDetails=True, supportsLunaReserve=False)
        limits = usage.get("rateLimits") or {}
        if (
            usage.get("ordinaryUsageAllowed") is not True
            or not limits
            or limits.get("spendControlReached")
            or limits.get("rateLimitReachedType")
            or any((limits.get(w) or {}).get("usedPercent", 0) >= 100 for w in ("primary", "secondary"))
        ):
            raise RuntimeError(
                "Codex did not confirm available included usage. Check Settings > Usage and the CLI version."
            )
        # The plan can run out between this check and completion. By default do not start
        # with a balance Codex could automatically spend, even if included usage remains.
        credits = limits.get("credits") or {}
        if not allow_credit_balance and (
            credits.get("hasCredits") is not False or credits.get("unlimited") is not False
        ):
            raise RuntimeError(
                "CodexLM cannot confirm there are no spendable credits. Check Settings > Usage. "
                "See the credit balance warning in rlm_harness/community/README.md."
            )

    def start(self, model: str, cwd: str, system: str | None) -> str:
        result = self.rpc(
            "thread/start",
            model=model,
            modelProvider="openai",
            allowProviderModelFallback=False,
            serviceTier="default",
            cwd=cwd,
            sandbox="read-only",
            approvalPolicy="never",
            ephemeral=True,
            environments=[],
            isolatedDynamicTools=True,
            dynamicTools=[],
            # CLI 0.179.0 sent baseInstructions twice for gpt-6.3-astra. An explicit empty
            # base and one developer message also work for a plain subcall. See docs/VERIFY.md.
            baseInstructions="",
            developerInstructions=system or "Answer the user.",
        )
        thread = result.get("thread") or {}
        if (
            result.get("isolatedDynamicTools") is not True
            or thread.get("ephemeral") is not True
            or thread.get("environments") != []
            or result.get("instructionSources")
            or result.get("approvalPolicy") != "never"
            or (result.get("sandbox") or {}).get("type") != "readOnly"
            or result.get("modelProvider") != "openai"
            or result.get("model") != model
            or result.get("serviceTier") != "default"
            or not thread.get("id")
        ):
            raise RuntimeError(
                "Codex did not confirm isolatedDynamicTools, an ephemeral thread and the requested "
                "model at standard speed. Check the CLI version and configuration."
            )
        return thread["id"]

    def turn(self, thread: str, prompt: str, schema: dict | None) -> tuple[str, str, dict]:
        params = {
            "threadId": thread,
            "input": [{"type": "text", "text": prompt, "text_elements": []}],
            "serviceTierForTurn": "default",
            "effort": "low",
        }
        if schema is not None:
            params["outputSchema"] = schema
        # Notifications may be interleaved with RPC responses. Match even an early
        # completion to the id the server assigned before accepting its answer.
        pending: deque[dict] = deque()
        result = self.rpc("turn/start", pending=pending, **params)
        turn_id = (result.get("turn") or {}).get("id")
        if not turn_id:
            raise RuntimeError("Codex turn/start returned no turn id")
        text = ""
        usage = {}
        while True:
            event = pending.popleft() if pending else self._read()
            data = event.get("params") or {}
            if data.get("threadId") != thread:
                continue
            method = event.get("method")
            if method == "turn/completed":
                turn = data.get("turn") or {}
                if turn.get("id") != turn_id:
                    continue
                if turn.get("status") != "completed" or turn.get("error"):
                    raise RuntimeError("Codex turn failed or was interrupted")
                return turn_id, text, usage
            if data.get("turnId") != turn_id:
                continue
            if method == "thread/tokenUsage/updated":
                # Cumulative for this one-turn thread. Never sum successive snapshots.
                usage = data["tokenUsage"]["total"]
            elif method in ("item/started", "item/completed"):
                item = data["item"]
                if item["type"] not in ("userMessage", "agentMessage", "reasoning"):
                    raise RuntimeError("Unexpected item in a tool-free Codex turn")
                if (
                    method == "item/completed" and item["type"] == "agentMessage"
                    and item.get("phase") in (None, "final_answer")
                ):
                    text = item["text"]


class _CodexCall(_CliCall):
    # Serialize the allowance check and turn across both roles on one local account.
    _slots = threading.BoundedSemaphore(1)

    def __init__(self, model: str, executable: str, timeout_s: float, allow_credit_balance: bool) -> None:
        self._model = model
        self._executable = executable
        self._timeout_s = timeout_s
        self._allow_credit_balance = allow_credit_balance

    def _timed_out(self) -> TimeoutError:
        return TimeoutError(f"Codex call timed out after {self._timeout_s}s")

    def _run(self, request: Any, deadline: float, cancelled: threading.Event | None) -> Any:
        system, prompt = _request_to_prompts(request, "CodexLM")
        if request.tools or (system is not None and not isinstance(system, str)):
            raise TypeError("CodexLM takes text prompts without API tools")
        schema = _schema_of(request.config.response_format)
        if request.config.response_format and schema is None:
            raise ValueError("CodexLM requires an object JSON schema for structured output")

        def exchange() -> tuple[str, str, dict]:
            session = _Session(proc)
            session.initialize()
            session.check_access(allow_credit_balance=self._allow_credit_balance)
            self._remaining(deadline, cancelled)
            thread = session.start(self._model, root, system)
            self._remaining(deadline, cancelled)
            result = session.turn(thread, prompt, schema)
            proc.stdin.close()
            # Drain any trailing notifications so the server can shut down on EOF.
            for _ in proc.stdout:
                pass
            return result

        # Reads AND writes can block (e.g. a long planner prompt). Only the I/O thread touches
        # the pipes while the caller watches the deadline and owns the process group.
        with (
            tempfile.TemporaryDirectory(prefix="rlm-codex-") as root,
            concurrent.futures.ThreadPoolExecutor(1) as io,
        ):
            self._remaining(deadline, cancelled)
            with subprocess.Popen(
                [self._executable, "app-server", "--listen", "stdio://", "-c", 'model_provider="openai"'],
                cwd=root,
                env={k: v for k, v in os.environ.items() if k.upper() in _ENV_KEYS},
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                **_start_options(),
            ) as proc:
                try:
                    future = io.submit(exchange)
                    while not future.done():
                        concurrent.futures.wait([future], timeout=self._remaining(deadline, cancelled))
                    turn_id, text, usage = future.result()
                    while proc.returncode is None:
                        try:
                            proc.wait(timeout=self._remaining(deadline, cancelled))
                        except subprocess.TimeoutExpired:
                            pass
                    if proc.returncode:
                        raise RuntimeError(f"Codex app-server exited {proc.returncode}")
                except BaseException:
                    if proc.returncode is None:
                        _kill(proc)
                    raise

        if not text:
            logger.warning("Codex turn %s returned no final answer. Returning an empty completion.", turn_id)
        lm15 = dspy.lm15
        return lm15.Response(
            id=turn_id,
            model=CODEX_PREFIX + self._model,
            message=lm15.Message(role="assistant", parts=[lm15.TextPart(text=text)]),
            finish_reason="stop",
            usage=lm15.Usage(
                input_tokens=usage.get("inputTokens"),
                output_tokens=usage.get("outputTokens"),
                cache_read_tokens=usage.get("cachedInputTokens"),
                cache_write_tokens=usage.get("cacheWriteInputTokens"),
                reasoning_tokens=usage.get("reasoningOutputTokens"),
            ),
        )


class _AsyncCodexEngine:
    def __init__(self, call: _CodexCall) -> None:
        self._call = call

    async def complete(self, request: Any) -> Any:
        return await self._call.acomplete(request)


class CodexLM(dspy.LM):
    """Run one isolated Codex turn per candidate through a personal ChatGPT subscription.

    Use a bare model id with this constructor or `codex/<id>` with configure(). The official
    CLI handles login. A missing or negative included-usage check stops the call. The check
    cannot reserve quota or disable credit spending on the account. By default a spendable or
    unknown credit balance also stops the call. Pass allow_credit_balance=True only if you accept
    the risk of automatic spend. The included-usage check still applies. See community/README.md.

    The deadline includes waiting behind other Codex calls. A timeout or cancellation of an
    awaited call stops the local process tree. Sampling knobs such as max_tokens do not cap a
    Codex turn. Keep n=1 to avoid paying for multiple candidates.
    """

    def __init__(
        self,
        model: str,
        *,
        timeout_s: float = 600.0,
        executable: str | os.PathLike[str] | None = None,
        allow_credit_balance: bool = False,
        **kwargs: Any,
    ) -> None:
        if not isinstance(model, str) or not model.strip():
            raise ValueError("CodexLM needs a Codex model id")
        _validate_timeout("CodexLM", timeout_s)
        model = model.strip()
        if not isinstance(allow_credit_balance, bool):
            raise TypeError("CodexLM allow_credit_balance must be a bool")
        call = _CodexCall(model, _resolve_executable(executable), timeout_s, allow_credit_balance)
        _note_constructed("CodexLM")
        n = kwargs.get("n")
        if isinstance(n, int) and n > 1:
            logger.warning("CodexLM(n=%d) costs %d separate Codex calls per LM call.", n, n)
        kwargs.setdefault("cache", False)
        super().__init__(
            model=CODEX_PREFIX + model, engine=call, async_engine=_AsyncCodexEngine(call), **kwargs
        )
