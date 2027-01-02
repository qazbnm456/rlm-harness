"""CodexLM against a scripted stdio peer. No login, inference or vendor package required."""

from __future__ import annotations

import asyncio
import functools
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

dspy = pytest.importorskip("dspy")

import rlm_harness
from rlm_harness import RLMConfig, RLMTask, _dspy_compat, community, configure, isolation, run_in_subprocess
from rlm_harness.community import CodexLM, codex_lm
from rlm_harness.testing import ScriptedInterpreter, submit

# Run as a real child so we test both pipes, working directory, environment and teardown.
_SERVER = r'''
import json, os, pathlib, sys, time
root = pathlib.Path(__file__).parent
mode = (root / "mode").read_text()
def record(obj):
    with (root / "log").open("a", encoding="utf-8") as log:
        log.write(json.dumps(obj) + "\n")
def send(**msg):
    print(json.dumps(msg), flush=True)
def notify(method, **data):
    send(method=method, params={"threadId": "th", "turnId": "tu", **data})

record({"argv": sys.argv[1:], "env": sorted(os.environ), "cwd": os.getcwd(), "pid": os.getpid()})
for line in sys.stdin.buffer:
    msg = json.loads(line)
    record(msg)
    name = msg["method"]
    p = msg.get("params", {})
    if name == "initialize":
        r = {}
    elif name == "initialized":
        continue
    elif name == "config/read":
        r = {"config": {"model_provider": "openai", "chatgpt_base_url": "https://chatgpt.com/backend-api/"}}
        if mode == "endpoint":
            r["config"]["openai_base_url"] = "https://example.invalid/SECRET"
    elif name == "account/read":
        account = {"type": "chatgpt", "planType": "plus"}
        if mode == "apiKey": account = {"type": "apiKey"}
        if mode == "signed_out": account = None
        if mode == "metered": account["planType"] = "enterprise_cbp_usage_based"
        r = {"account": account, "requiresOpenaiAuth": True}
    elif name == "account/rateLimits/read":
        limits = {"limitId": "codex", "primary": {"usedPercent": 40},
                  "credits": {"hasCredits": False, "unlimited": False}}
        r = {"ordinaryUsageAllowed": True, "rateLimits": limits}
        if mode == "balance": limits["credits"]["hasCredits"] = True
        if mode == "unlimited": limits["credits"]["unlimited"] = True
        if mode == "no_balance_info": del limits["credits"]
        if mode == "blocked":
            r["ordinaryUsageAllowed"] = False
            limits["credits"]["hasCredits"] = True
        if mode == "unknown": del r["ordinaryUsageAllowed"]
        if mode == "spent": limits["secondary"] = {"usedPercent": 100}
        if mode == "rpc_error":
            send(id=msg["id"], error={"code": -1, "message": "SECRET"})
            continue
    elif name == "thread/start":
        model = p["model"]
        r = {"isolatedDynamicTools": True, "thread": {"id": "th", "ephemeral": True, "environments": []},
             "modelProvider": "openai", "model": model, "serviceTier": "default", "instructionSources": [],
             "approvalPolicy": "never", "sandbox": {"type": "readOnly", "networkAccess": False}}
        if mode == "old": del r["isolatedDynamicTools"]
        if mode == "unisolated": r["isolatedDynamicTools"] = False
        if mode == "persistent": r["thread"]["ephemeral"] = False
        if mode == "instructions": r["instructionSources"] = ["AGENTS.md"]
        if mode == "provider": r["modelProvider"] = "other"
        if mode == "fallback": r["model"] = "other"
        if mode == "fast": r["serviceTier"] = "priority"
        if mode == "slow_reader":
            send(id=msg["id"], result=r)
            time.sleep(60)
        notify("thread/started")
    elif name == "turn/start":
        if mode == "early":
            notify("item/completed", item={"type": "agentMessage", "text": "early answer"})
        send(id=msg["id"], result={"turn": {"id": "tu", "status": "inProgress"}})
        if mode == "hang":
            (root / "waiting").touch()
            time.sleep(60)
        if mode == "eof": sys.exit(0)
        if mode == "invalid": print("SECRET", flush=True); sys.exit(0)
        if mode == "approval":
            send(id=27, method="item/commandExecution/requestApproval", params={})
            continue
        if mode == "tool": notify("item/started", item={"type": "commandExecution"})
        if mode != "no_usage":
            for tokens in [5, 15]:
                total = {"inputTokens": tokens, "cachedInputTokens": 4, "outputTokens": 7,
                         "reasoningOutputTokens": 3, "totalTokens": tokens + 7}
                notify("thread/tokenUsage/updated", tokenUsage={"total": total})
        text = "ok"
        if model == "planner":
            text = json.dumps({"plan": "check", "code": "print(llm_query('leaf'))"})
        if mode not in ("empty", "early"):
            notify("item/completed", item={"type": "agentMessage", "text": text, "phase": "final_answer"})
        notify("item/completed", item={"type": "agentMessage", "text": "notes", "phase": "commentary"})
        notify("item/completed", item={"type": "agentMessage", "text": "other"}, turnId="different")
        notify("turn/completed", turn={"id": "tu", "status": "failed"}, threadId="other")
        status = mode if mode in ("failed", "interrupted") else "completed"
        notify("turn/completed", turn={"id": "tu", "status": status, "items": []})
        if mode == "exit": sys.exit(7)
        continue
    else:
        raise AssertionError(name)
    send(id=msg["id"], result=r)
'''


class _Server:
    def __init__(self, root, monkeypatch):
        self.root = root
        script = root / "peer.py"
        script.write_text(_SERVER, encoding="utf-8")
        self.mode("ok")
        self.processes = []
        popen = subprocess.Popen

        def launch(argv, **kwargs):
            if argv[1:2] != ["app-server"]:
                return popen(argv, **kwargs)  # Windows process-tree cleanup uses taskkill.
            assert argv[0] == sys.executable
            proc = popen([sys.executable, str(script), *argv[1:]], **kwargs)
            self.processes.append(proc)
            return proc

        monkeypatch.setattr(codex_lm, "_resolve_executable", lambda _: sys.executable)
        monkeypatch.setattr(subprocess, "Popen", launch)

    def mode(self, kind):
        (self.root / "mode").write_text(kind, encoding="utf-8")

    def calls(self, method):
        rows = (self.root / "log").read_text(encoding="utf-8").splitlines()
        return [r.get("params", r) for r in map(json.loads, rows) if r.get("method") == method]


@pytest.fixture
def peer(tmp_path, monkeypatch):
    return _Server(tmp_path, monkeypatch)


def _complete(lm, prompt="hello"):
    t = dspy.lm15
    req = t.Request(model=lm.model, messages=[t.Message(role="user", parts=[t.TextPart(text=prompt)])])
    return lm.engine.complete(req)


def test_route_is_community_only_and_warns_once(monkeypatch, caplog):
    route = community.route_for("codex/id")
    assert route.prefix == codex_lm.CODEX_PREFIX == "codex/"
    assert route.vendor_permission == community.NOT_EXPLICIT
    assert community.route_for("openai-codex:id") is None
    assert not hasattr(rlm_harness, "CodexLM")
    assert "CodexLM" not in rlm_harness.__all__
    monkeypatch.setattr(community, "_noted", set())
    for _ in range(2):
        CodexLM("id", executable=sys.executable)
    assert sum("community/README.md" in r.getMessage() for r in caplog.records) == 1


@pytest.mark.parametrize("kw", [{"timeout_s": n} for n in (0, -1, True, None, float("inf"), float("nan"))]
                         + [{"api_key": "x"}, {"base_url": "http://unused.invalid"}, {"timeout": 5}])
def test_invalid_deadlines_and_connection_options_are_rejected(kw):
    with pytest.raises(ValueError):
        CodexLM("id", executable=sys.executable, **kw)


def test_executable_and_model_validation(tmp_path):
    with pytest.raises(ValueError, match="model id"):
        CodexLM(" ")
    with pytest.raises(FileNotFoundError, match="codex login"):
        CodexLM("id", executable=tmp_path / "missing")


def test_configure_runs_a_real_planner_and_sub_call_without_api_credentials(peer, monkeypatch):
    class Task(RLMTask):
        signature = "q: str -> answer: str"
        output_field = "answer"

    configure(RLMConfig(main_model="codex/planner", sub_model="codex/leaf",
                        base_url="https://ignored.invalid", api_key="SECRET", observe=False))
    for key in ("OPENAI_API_KEY", "CODEX_API_KEY", "OPENAI_BASE_URL", "RLM_API_KEY", "CODEX_THREAD_ID"):
        monkeypatch.setenv(key, "SECRET")
    monkeypatch.setenv("CODEX_HOME", str(peer.root))

    def query(tools, variables):
        return submit({"answer": tools["llm_query"]("leaf")})

    answer = asyncio.run(Task(interpreter=ScriptedInterpreter([query])).arun(q="check"))
    assert answer == "ok"
    planner, leaf = peer.calls("thread/start")
    assert [planner["model"], leaf["model"]] == ["planner", "leaf"]
    assert "SUBMIT" in planner["developerInstructions"]
    assert leaf["developerInstructions"] == "Answer the user."
    for thread, info in zip((planner, leaf), peer.calls(None), strict=True):
        assert info["argv"] == ["app-server", "--listen", "stdio://", "-c", 'model_provider="openai"']
        assert "CODEX_HOME" in info["env"]
        assert not {"OPENAI_API_KEY", "CODEX_API_KEY", "OPENAI_BASE_URL",
                    "RLM_API_KEY", "CODEX_THREAD_ID"}.intersection(info["env"])
        assert not Path(thread["cwd"]).exists()
        assert thread["isolatedDynamicTools"] and thread["ephemeral"]
        assert thread["dynamicTools"] == thread["environments"] == []
        assert thread["baseInstructions"] == ""
        assert thread["approvalPolicy"] == "never" and thread["sandbox"] == "read-only"
        assert thread["modelProvider"] == "openai" and thread["serviceTier"] == "default"
    for init in peer.calls("initialize"):
        assert init["capabilities"]["experimentalApi"] is True
        assert init["clientInfo"]["name"] == "rlm_harness"
    main, sub = peer.calls("turn/start")
    assert set(main["outputSchema"]["properties"]) == {"plan", "code"}
    assert "outputSchema" not in sub
    assert main["serviceTierForTurn"] == sub["serviceTierForTurn"] == "default"
    assert main["effort"] == sub["effort"] == "low"
    assert sub["input"][0]["text"] == "leaf"
    assert "SECRET" not in (peer.root / "log").read_text(encoding="utf-8")


@pytest.mark.parametrize("mode", ["apiKey", "signed_out", "metered", "endpoint", "blocked", "unknown",
                                  "balance", "unlimited", "no_balance_info", "spent", "rpc_error",
                                  "old", "unisolated", "persistent",
                                  "provider", "fallback", "fast", "instructions"])
def test_refusals_never_start_a_turn_or_leak_the_prompt(peer, mode):
    peer.mode(mode)
    with pytest.raises(RuntimeError, match="Codex") as exc:
        _complete(CodexLM("id"), "private prompt")
    assert "SECRET" not in str(exc.value)
    assert not peer.calls("turn/start")
    assert "private prompt" not in (peer.root / "log").read_text(encoding="utf-8")
    assert peer.processes[0].poll() is not None


def test_accepting_a_credit_balance_still_requires_included_usage(peer):
    with pytest.raises(TypeError, match="allow_credit_balance"):
        CodexLM("id", allow_credit_balance="false")
    lm = CodexLM("id", allow_credit_balance=True)
    peer.mode("balance")
    assert lm("hi") == ["ok"]
    peer.mode("blocked")
    with pytest.raises(RuntimeError, match="included usage"):
        _complete(lm)
    assert len(peer.calls("turn/start")) == 1


@pytest.mark.parametrize("mode", ["failed", "interrupted", "approval", "tool", "eof", "invalid", "exit"])
def test_protocol_and_process_failures_stop_after_one_call(peer, mode):
    peer.mode(mode)
    lm = CodexLM("id")
    assert lm.num_retries > 0
    with pytest.raises(dspy.LMError) as exc:
        lm("hi")
    assert _dspy_compat.is_fast_fail_lm_error(exc.value)
    assert "SECRET" not in str(exc.value)
    assert len(peer.processes) == 1
    assert peer.processes[0].poll() is not None


def test_long_utf8_input_and_only_the_final_answer_and_last_usage_snapshot(peer):
    lm = CodexLM("id")
    prompt = "/review " + "檢查" * 80000
    response = _complete(lm, prompt)
    assert peer.calls("turn/start")[0]["input"][0]["text"] == prompt
    assert response.text == "ok" and response.id == "tu"
    assert response.usage.input_tokens == 15
    assert response.usage.output_tokens == 7
    assert response.usage.cache_read_tokens == 4
    assert response.usage.reasoning_tokens == 3
    with dspy.track_usage() as tracker:
        assert asyncio.run(lm.acall(prompt="hello")) == ["ok"]
    assert tracker.get_total_tokens()["codex/id"]["total_tokens"] == 22
    peer.mode("no_usage")
    with dspy.track_usage() as tracker:
        lm("hello")
    assert tracker.get_total_tokens() == {}
    peer.mode("empty")
    assert lm("hello") == [""]
    peer.mode("early")
    assert lm("hello") == ["early answer"]


def test_a_copy_keeps_both_engines_and_candidates_cost_calls(peer, caplog):
    lm = CodexLM("id", n=2)
    assert "2 separate Codex calls" in caplog.text
    dup = _dspy_compat.copy_lm(lm, rollout_id=1)
    assert not _dspy_compat.lm_cache_is_live(dup)
    assert _dspy_compat.lm_cache_is_live(CodexLM("id", cache=True))
    assert dup("hello") == ["ok", "ok"]
    assert asyncio.run(dup.acall(prompt="hello")) == ["ok", "ok"]
    assert len(peer.calls("account/rateLimits/read")) == len(peer.calls("turn/start")) == 4


def test_binary_input_fails_before_spawn(peer):
    t = dspy.lm15
    part = t.BinaryPart(data="AA==", media_type="image/png")
    req = t.Request(model="codex/id", messages=[t.Message(role="user", parts=[part])])
    with pytest.raises(TypeError, match="CodexLM cannot send"):
        CodexLM("id").engine.complete(req)
    assert not peer.processes


def test_history_keeps_roles_and_never_flattens_thinking_as_text(peer):
    lm = CodexLM("id")
    t = dspy.lm15
    history = [t.Message(role=role, parts=[t.TextPart(text=text)])
               for role, text in [("user", "one"), ("assistant", "two"), ("user", "three")]]
    assert lm(t.Request(model=lm.model, messages=history)).text == "ok"
    prompt = peer.calls("turn/start")[0]["input"][0]["text"]
    assert prompt == "User: one\n\nAssistant: two\n\nUser: three\n\nAssistant:"
    msg = t.Message(role="assistant", parts=[t.ThinkingPart(text="private")])
    with pytest.raises(TypeError, match="ThinkingPart"):
        lm.engine.complete(t.Request(model=lm.model, messages=[msg]))
    assert len(peer.processes) == 1


def test_deadline_kills_even_a_blocked_stdin_write(peer):
    peer.mode("slow_reader")
    with pytest.raises(TimeoutError):
        _complete(CodexLM("id", timeout_s=1), "x" * 1_000_000)
    assert peer.calls("thread/start")
    assert peer.processes[0].poll() is not None


def test_cancellation_and_queue_deadline_are_shared_between_roles(peer):
    peer.mode("hang")

    async def run():
        active = asyncio.create_task(CodexLM("id", timeout_s=30).acall(prompt="active"))
        end = time.monotonic() + 10
        while not (peer.root / "waiting").exists():
            assert time.monotonic() < end
            await asyncio.sleep(0.01)
        with pytest.raises(TimeoutError):
            await asyncio.to_thread(_complete, CodexLM("second", timeout_s=0.15))
        queued = asyncio.create_task(CodexLM("queued").acall(prompt="cancel"))
        await asyncio.sleep(0.1)
        for task in (queued, active):
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

    asyncio.run(run())
    assert len(peer.processes) == 1 and peer.processes[0].poll() is not None
    peer.mode("ok")
    assert CodexLM("id", timeout_s=5)("hi") == ["ok"]


def _running(pid):
    """Asked with no signal that could land on another process. A process that was ended and
    not collected yet is not running, and in a container an orphan may never be collected."""
    try:
        os.kill(pid, 0)
    except (ProcessLookupError, PermissionError):
        return False
    if not os.path.isdir("/proc/self"):
        return True  # No procfs, as on macOS, to tell such a process apart.
    try:
        return Path(f"/proc/{pid}/stat").read_text(encoding="utf-8").rsplit(")", 1)[-1].split()[0] != "Z"
    except (FileNotFoundError, ProcessLookupError):
        return False  # Collected while this looked.


def _hang_in(tool, root):
    """A run whose planner answers and whose sub-call never does. Module-level: a spawned child runs it."""
    class Task(RLMTask):
        signature = "q: str -> answer: str"
        output_field = "answer"

    peer = _Server(Path(root), pytest.MonkeyPatch())
    configure(RLMConfig(main_model="codex/planner", sub_model="codex/leaf", observe=False))

    def query(tools, variables):
        peer.mode("hang")
        return submit({"answer": str(tools[tool]("leaf" if tool == "llm_query" else ["leaf"]))})

    return Task(interpreter=ScriptedInterpreter([query])).run(q="check")


@pytest.mark.skipif(os.name == "nt", reason="On Windows a run_in_subprocess timeout ends the child alone.")
@pytest.mark.parametrize(("tool", "grace_period_s", "stopped"),
                         [("llm_query", 20, True), ("llm_query_batched", 1, False)])
def test_a_run_in_subprocess_timeout_stops_the_cli_under_llm_query_only(
    peer, monkeypatch, tool, grace_period_s, stopped
):
    """The CLI has a session of its own, so only the call that started it can end it. The timeout
    reaches that call on the child's main thread, where `llm_query` runs. `llm_query_batched` runs
    even one prompt on a worker thread: its CLI is left running. That half pins a known limit.

    The first child leaves as soon as it has ended its CLI. The second is killed at the end of the
    grace period. Both periods stay well under the minute after which the peer stops waiting."""
    waiting = peer.root / "waiting"
    wait_for_a_result = isolation._wait_for_a_result
    give_up = time.monotonic() + 120

    def wait_once_the_cli_waits(process, receiver, deadline):
        # The limit counts from the sub-call. How long a child takes to get there varies.
        limit = deadline - time.monotonic()
        while process.is_alive() and not waiting.exists() and time.monotonic() < give_up:
            time.sleep(0.01)
        return wait_for_a_result(process, receiver, time.monotonic() + limit)

    monkeypatch.setattr(isolation, "_wait_for_a_result", wait_once_the_cli_waits)
    monkeypatch.setenv("TMPDIR", str(peer.root))  # A killed child leaves its CLI's working directory.
    with pytest.raises(TimeoutError):
        run_in_subprocess(
            functools.partial(_hang_in, tool, str(peer.root)), timeout_s=0.1, grace_period_s=grace_period_s
        )
    cli = peer.calls(None)[-1]["pid"]
    collected_by = time.monotonic() + 10
    while stopped and _running(cli) and time.monotonic() < collected_by:
        time.sleep(0.05)  # Where nothing tells an ended process from a running one until it is collected.
    running = _running(cli)
    if running:
        os.killpg(cli, signal.SIGKILL)  # The CLI leads its own group.
    assert running is not stopped
