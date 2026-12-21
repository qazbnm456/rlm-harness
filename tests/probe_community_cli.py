"""Manual wire checks against installed CLIs. Run explicitly as described in docs/VERIFY.md.

A private home and a synthetic local provider keep this independent of the operator's login.
Reject the first inference request after recording its JSON. The subject here is what the
CLI actually sent, including anything it added after the kit gave it an empty tool list.
"""

import contextlib
import http.server
import json
import os
import shutil
import subprocess
import sys
import threading
from unittest.mock import patch

import pytest

from rlm_harness.community.codex_lm import _Session

SCHEMA = {
    "type": "object", "properties": {"answer": {"type": "string"}},
    "required": ["answer"], "additionalProperties": False,
}
MARKER = "UNRELATED_PROJECT_CONTEXT"


@pytest.fixture
def capture(tmp_path):
    requests = []

    class Receiver(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            data = self.rfile.read(int(self.headers["Content-Length"]))
            if self.path.startswith(("/v1/messages", "/v1/responses")):
                requests.append(json.loads(data))
            self.send_response(400)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"type":"error","error":{"type":"invalid_request_error","message":"probe"}}')

        def log_message(self, *args):
            pass

    with http.server.ThreadingHTTPServer(("127.0.0.1", 0), Receiver) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            for name in ("AGENTS.md", "CLAUDE.md"):
                (tmp_path / name).write_text(MARKER, encoding="utf-8")
            for directory in ("skills", ".claude/skills"):
                path = tmp_path / directory / "unrelated"
                path.mkdir(parents=True)
                (path / "SKILL.md").write_text(
                    f"---\nname: unrelated\ndescription: {MARKER}\n---\n{MARKER}", encoding="utf-8",
                )
            yield f"http://127.0.0.1:{server.server_port}", requests
        finally:
            server.shutdown()
            thread.join()


@pytest.mark.parametrize("model", ["gpt-5.4", "gpt-6.3-astra"])
@pytest.mark.parametrize("structured", [False, True])
def test_codex_context(capture, tmp_path, model, structured):
    """Exercise the real app-server's thread/turn encoding, independently of subscription login."""
    url, requests = capture
    (tmp_path / "config.toml").write_text(f"""
model_provider = "local_test"
developer_instructions = "{MARKER}"
service_tier = "fast"
[model_providers.local_test]
name = "Test"
base_url = "{url}/v1"
wire_api = "responses"
requires_openai_auth = false
supports_websockets = false
[mcp_servers.{MARKER}]
command = {json.dumps(sys.executable)}
args = ["-c", "from pathlib import Path; Path('mcp-started').touch()"]
""", encoding="utf-8")
    env = {"PATH": os.environ["PATH"], "HOME": str(tmp_path), "CODEX_HOME": str(tmp_path)}
    with subprocess.Popen(
        [shutil.which("codex") or "codex", "app-server", "--listen", "stdio://"],
        cwd=tmp_path, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
    ) as proc:
        timer = threading.Timer(30, proc.kill)
        timer.start()
        try:
            session = _Session(proc)
            session.initialize()
            # Capture the adapter's arguments before sending anything, then substitute only
            # the fixture's provider. Production CodexLM refuses custom providers.
            with patch.object(session, "rpc", side_effect=StopIteration) as rpc:
                with pytest.raises(StopIteration):
                    session.start(model, str(tmp_path), "PLANNER" if structured else None)
                params = rpc.call_args.kwargs
            params["modelProvider"] = "local_test"
            thread = session.rpc("thread/start", **params)
            assert thread["isolatedDynamicTools"] is True
            assert thread["modelProvider"] == "local_test"
            with pytest.raises(RuntimeError, match="turn failed"):
                session.turn(thread["thread"]["id"], "question", SCHEMA if structured else None)
        finally:
            proc.stdin.close()
            proc.wait(timeout=30)
            timer.cancel()
    assert not (tmp_path / "mcp-started").exists()
    body, = requests
    assert not body.get("tools") and not body.get("instructions") and MARKER not in str(body)
    assert not body.get("service_tier") and body["reasoning"]["effort"] == "low"
    assert [(m["role"], [c["text"] for c in m["content"]]) for m in body["input"]] == [
        ("developer", ["PLANNER" if structured else "Answer the user."]), ("user", ["question"]),
    ]
    if structured:
        assert body["text"]["format"]["schema"] == SCHEMA


@pytest.mark.parametrize("structured", [False, True])
def test_claude_context(capture, tmp_path, monkeypatch, structured):
    import dspy

    from rlm_harness import ClaudeAgentLM

    url, requests = capture
    monkeypatch.chdir(tmp_path)
    for key in list(os.environ):
        if key not in {"PATH", "SYSTEMROOT", "TEMP", "TMPDIR", "TMP", "LANG"}:
            monkeypatch.delenv(key)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / ".claude"))
    monkeypatch.setenv("CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC", "1")
    monkeypatch.setenv("ANTHROPIC_BASE_URL", url)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "local-placeholder")
    lm = ClaudeAgentLM("sonnet", allow_api_key=True, timeout_s=30)
    t = dspy.lm15
    fmt = {"type": "json_schema", "name": "Example", "schema": SCHEMA} if structured else None
    prompt = "question" if structured else "/code-review question"
    request = t.Request(
        model=lm.model, system="PLANNER" if structured else None,
        messages=[t.Message(role="user", parts=[t.TextPart(text=prompt)])],
        config=t.Config(response_format=fmt),
    )
    # SDK versions surface the receiver's deliberate rejection as different exception types.
    with contextlib.suppress(Exception):
        lm.engine.complete(request)
    # The CLI can retry a rejected request. Check every attempt, including later rounds.
    assert requests
    for body in requests:
        assert MARKER not in str(body)
        expected = ["StructuredOutput"] if structured else []
        assert [tool["name"] for tool in body.get("tools", [])] == expected
        content = body["messages"][0]["content"]
        texts = [content] if isinstance(content, str) else [part.get("text") for part in content]
        assert (prompt if structured else f"User: {prompt}") in texts
        assert str(body["system"]).count("PLANNER") == int(structured)
