"""Common text, scheduling and process handling for local CLI engines."""

from __future__ import annotations

import asyncio
import os
import signal
import subprocess
import threading
import time
from typing import Any


def _user_prompt(messages: list[dict[str, Any]]) -> str:
    """Flatten dspy's message list into the ONE user message a single CLI turn takes.

    A single message passes through unchanged. For demos and RLM history, keep the roles
    and the order of the messages, as ClaudeAgentLM does.
    """
    if len(messages) == 1:
        return str(messages[0].get("content", ""))
    parts = [f"{m.get('role', 'user').capitalize()}: {m.get('content', '')}" for m in messages]
    parts.append("Assistant:")
    return "\n\n".join(parts)


def _message_text(message: Any, adapter: str) -> str:
    """The text of one ``lm15.Message``, refusing a part a text prompt cannot carry."""
    texts: list[str] = []
    for part in message.parts:
        # ThinkingPart has a .text too. Never replay reasoning as user input.
        if part.type != "text":
            raise TypeError(
                f"{adapter} cannot send a {type(part).__name__} part: each call sends one text "
                f"prompt. Use a plain dspy.LM for multimodal input."
            )
        texts.append(part.text)
    return "".join(texts)


def _request_to_prompts(request: Any, adapter: str) -> tuple[str | None, str]:
    """``(system prompt, user prompt)`` from an ``lm15.Request``. lm15 carries the system prompt
    in its own field (the planner seat arrives with one, the sub-LM seat with ``None``)."""
    messages = [{"role": m.role, "content": _message_text(m, adapter)} for m in (request.messages or ())]
    return (request.system or None, _user_prompt(messages))


def _schema_of(response_format: Any) -> dict[str, Any] | None:
    """The JSON Schema to enforce, or ``None`` for a plain completion.

    dspy canonicalises the kit's pydantic `response_format` into ``{"type": "json_schema",
    "schema": {...}}`` before the engine sees it, so the dict is the live case; a class is read
    too, for a caller assembling a request by hand. Both CLIs take object schemas here.
    """
    if response_format is None:
        return None
    if isinstance(response_format, dict):
        schema = response_format.get("schema")
    else:
        to_schema = getattr(response_format, "model_json_schema", None)
        schema = to_schema() if callable(to_schema) else None
    if isinstance(schema, dict) and schema.get("type") == "object":
        return schema
    return None


def _start_options() -> dict[str, Any]:
    # On POSIX, a process group lets _kill stop descendants too. The terminal's Ctrl-C
    # no longer reaches the CLI, so the thread running the call must clean up on interruption.
    if os.name == "nt":
        return {}
    return {"start_new_session": True}


def _kill(proc: subprocess.Popen) -> None:
    """End the CLI and every process it started."""
    if os.name == "nt":
        # By absolute path: a bare name is searched for in the current directory first.
        taskkill = os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32", "taskkill.exe")
        try:
            ended = subprocess.run(
                [taskkill, "/F", "/T", "/PID", str(proc.pid)],
                capture_output=True, timeout=10, check=False,
            ).returncode == 0
        except (OSError, subprocess.TimeoutExpired):
            ended = False
        if not ended:
            try:
                proc.kill()
            except OSError:
                pass
        return
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass


# Polling also makes a cancelled call give up its place in the queue.
_CANCEL_POLL_S = 0.05


class _Cancelled(Exception):
    """Ends the worker thread of a call whose awaiting task was cancelled. Nobody reads it."""


class _CliCall:
    """A call owns its child process. Each route shares its own slots across both LM roles."""

    _slots: threading.BoundedSemaphore
    _timeout_s: float

    def _timed_out(self) -> TimeoutError:
        raise NotImplementedError

    def _run(self, request: Any, deadline: float, cancelled: threading.Event | None) -> Any:
        raise NotImplementedError

    def _remaining(self, deadline: float, cancelled: threading.Event | None) -> float:
        if cancelled is not None and cancelled.is_set():
            raise _Cancelled()
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise self._timed_out()
        return remaining if cancelled is None else min(remaining, _CANCEL_POLL_S)

    def complete(self, request: Any, cancelled: threading.Event | None = None) -> Any:
        deadline = time.monotonic() + self._timeout_s
        while not self._slots.acquire(timeout=self._remaining(deadline, cancelled)):
            pass
        try:
            self._remaining(deadline, cancelled)
            return self._run(request, deadline, cancelled)
        finally:
            self._slots.release()

    async def acomplete(self, request: Any) -> Any:
        cancelled = threading.Event()
        try:
            return await asyncio.to_thread(self.complete, request, cancelled)
        except BaseException:
            # Only the worker signals and reaps the child. Killing here could block the loop
            # on Windows or signal a pid the worker had just collected. Also covers GeneratorExit.
            cancelled.set()
            raise
