"""Example: a container-backed ISOLATED runner for ``make_command_tool``.

rlm-harness ships NO command executor on purpose. The runner's isolation IS the
security boundary (see ``rlm_harness/tools/command.py``). This example shows the
reference pattern: run each model-chosen command inside a disposable, network-off
Docker container with the workspace mounted READ-ONLY, so a command the model
chooses (or is steered into by untrusted content it read) cannot touch the host,
reach the network, or persist.

This is a STATELESS **inspect** runner: a fresh container per call with a read-only
mount, so nothing persists between commands. Good for read-only investigation (grep,
find, cat). An edit-build-test loop needs a STATEFUL runner instead:
keep one sandbox alive and `docker exec` into it per call (or hold an E2B / Modal /
Daytona sandbox handle, or a SWE-ReX ``BashSession``). That fits the SAME
``make_command_tool(runner)`` seam with no API change: only the runner's lifecycle
differs. Isolation stays the runner's job either way.

Use Docker and configure the models and sandbox as in examples/README.md.
Choose a working tree safe to share with the model. Read-only files are still readable.

    docker pull python:3.11-slim
    uv run python -m examples.command_runner

Harden further for genuinely untrusted code: a VM / microVM (Firecracker, or a managed
E2B/Modal sandbox) instead of a container, for kernel-level isolation. A command
allowlist is NOT a substitute for this isolation.
"""

from __future__ import annotations

import asyncio
import os
import subprocess
import time
from uuid import uuid4

from rlm_harness import RLMConfig, RLMTask, TraceRecorder, configure
from rlm_harness.tools import CommandResult, make_command_tool


def make_docker_runner(
    *, image: str = "python:3.11-slim", workdir: str, timeout: float = 30.0
):
    """Build a SYNC runner that executes a command in a throwaway, network-off
    container with ``workdir`` mounted read-only at ``/work``. Returns a
    ``CommandResult``: matching ``make_command_tool``'s ``runner`` contract."""

    def run(command: list | str) -> CommandResult:
        # A shell string runs via `sh -c`; an argv list is passed through literally. `timeout`
        # runs INSIDE the container so a runaway command is killed daemon-side: a subprocess
        # timeout would only SIGKILL the `docker run` client and leave the container running.
        payload = ["sh", "-c", command] if isinstance(command, str) else list(command)
        inner = ["timeout", "--signal=KILL", str(timeout), *payload]
        argv = [
            "docker", "run", "--rm",
            "--network=none",             # no egress: cannot exfiltrate or phone home
            "--user", "65534:65534",      # nobody: no root inside the container
            "--read-only",                # immutable rootfs
            "--tmpfs", "/tmp:rw,noexec,nosuid,size=64m",  # scratch that never touches the host
            "--memory=512m", "--cpus=1", "--pids-limit=256",  # cap the blast radius of a fork/OOM bomb
            "-v", f"{workdir}:/work:ro",  # workspace visible but NOT writable
            "-w", "/work",
            image, *inner,
        ]
        started = time.monotonic()
        # Outer timeout is a backstop above the in-container one (container startup + kill grace).
        # check=False: a non-zero exit is the RESULT being reported, not an error to raise.
        proc = subprocess.run(
            argv, capture_output=True, encoding="utf-8", errors="replace", timeout=timeout + 15, check=False,
        )
        return CommandResult(
            exit_code=proc.returncode,
            stdout=proc.stdout,
            stderr=proc.stderr,
            duration_ms=(time.monotonic() - started) * 1000.0,
        )

    return run


class Inspect(RLMTask):
    signature = "request: str -> answer: str"
    output_field = "answer"
    instructions = (
        "Use run_command(command) to inspect the read-only workspace in a network-off container. "
        "Check the exit code before relying on stdout. If the tool returns a string, it describes "
        "a refusal or runner error. Report any limitation that prevents answering the question."
    )

    def __init__(self, workdir: str, **kw):
        # The runner is the security boundary; make_command_tool only wraps it (sync
        # contract + tracing). The kit ships no runner: we supply the isolated one.
        self.tools = [make_command_tool(make_docker_runner(workdir=workdir))]
        super().__init__(**kw)


async def main() -> None:
    configure(RLMConfig.from_env())
    task = Inspect(workdir=os.getcwd())
    with TraceRecorder("./traces/command-run.jsonl", run_id=f"command-{uuid4().hex}"):
        answer = await task.arun(request="How many Python files are in this project?")
    print(answer)


if __name__ == "__main__":
    asyncio.run(main())
