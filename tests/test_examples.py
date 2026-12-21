"""Exercise the shipped entry points with real dspy.RLM and scripted model and REPL turns."""

import asyncio
import json
import os
import subprocess
import sys
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace

import pytest

from rlm_harness import MemoryStore, RLMConfig, configure, group_by_run, load_events
from rlm_harness.testing import ScriptedInterpreter, scripted_lm, submit

ROOT = Path(__file__).resolve().parents[1]
SUMMARIES = {
    "mini_run": ("openai/offline", "openai/offline"),
    "codex_lm": ("codex/astra", "codex/astra"),
    "antigravity_lm": ("agy/flash", "agy/flash"),
    "claude_agent_lm": ("claude-agent-sdk/sonnet", "claude-agent-sdk/haiku"),
}


def test_every_example_has_a_smoke_test():
    assert {path.stem for path in (ROOT / "examples").glob("*.py")} == {
        *SUMMARIES, "memory_run", "large_text_run", "command_runner",
        "harness_run", "harness_local_run", "harness_serve",
    }


@pytest.fixture
def demo(tmp_path, monkeypatch):
    from rlm_harness import task

    for key in list(os.environ):
        if key.startswith(("RLM_", "AI_", "SUB_AI_")) or key in {"SKILLS_DIR", "RESEARCH_TOPIC"}:
            monkeypatch.delenv(key)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("RLM_MAIN_MODEL", "openai/offline")
    monkeypatch.setenv("RLM_MEMORY_DIR", str(tmp_path))
    monkeypatch.setenv("AGY_MODEL", " flash ")
    monkeypatch.setenv("CODEX_MODEL", " astra ")

    def run(name, *steps):
        module = import_module(f"examples.{name}")
        # Configure synchronously so a short-lived asyncio task never owns dspy's global settings.
        turns = []
        if name in SUMMARIES:
            turns.append({"plan": "read", "code": "print(document)"})
        for step in steps:
            if isinstance(step, dict):
                (field, value), = step.items()
                code = f"SUBMIT({field}={value!r})"
            else:
                code = "print(1)"  # the interpreter step exercises the tool and submits
            turns.append({"plan": "answer", "code": code})
        lm = scripted_lm(turns)
        configure(RLMConfig(main_model="offline", sub_model="offline"), main_lm=lm, sub_lm=lm)
        configs, grants = [], []
        script = iter(steps)

        def build(kind, **kwargs):
            assert kind == "pyodide"
            grants.extend(kwargs["read_paths"])
            read = [lambda _tools, env: env["document"]] if name in SUMMARIES else []
            return ScriptedInterpreter([*read, next(script)])

        def offline(cfg, **injected):
            configs.append(cfg)
            if name == "claude_agent_lm":
                assert injected == {"main_lm": "sonnet", "sub_lm": "haiku"}
            return configure(cfg, main_lm=lm, sub_lm=lm)

        if name == "claude_agent_lm":
            monkeypatch.setattr(module, "ClaudeAgentLM", str)
        monkeypatch.setattr(module, "configure", offline)
        monkeypatch.setattr(task, "build_interpreter", build)
        asyncio.run(module.main())
        assert len(configs) == 1 and not list(script)
        return configs[0], grants

    return run


@pytest.mark.parametrize("name", SUMMARIES)
def test_typed_summary_and_separate_rollouts(name, demo, capsys):
    for _ in range(2):
        cfg, _grants = demo(name, submit({"summary": {"title": "RLM", "gist": "A short summary."}}))
        assert (cfg.main_model, cfg.sub_model) == SUMMARIES[name]
        if name != "mini_run":
            assert (cfg.max_iterations, cfg.max_llm_calls) == (3, 1)
        out = capsys.readouterr().out
        assert '"gist": "A short summary."' in out
        if name == "mini_run":
            assert "exported 2 RL step" in out
    runs = group_by_run(load_events(f"traces/{name}.jsonl"))
    assert len(runs) == 2
    for events in runs.values():
        assert {"turn_output", "main_step", "result", "run_end"} <= {e["type"] for e in events}


@pytest.mark.parametrize("name,key,prefix", [
    ("codex_lm", "CODEX_MODEL", "codex/"), ("antigravity_lm", "AGY_MODEL", "agy/"),
])
def test_bad_cli_id_stops_before_configure(name, key, prefix, monkeypatch):
    module = import_module(f"examples.{name}")
    monkeypatch.setattr(module, "configure", lambda *_: pytest.fail("unexpected model setup"))
    for value in ("   ", prefix + "model"):
        monkeypatch.setenv(key, value)
        with pytest.raises(SystemExit, match=key):
            asyncio.run(module.main())


def test_research_uses_a_bundled_note_from_any_working_directory(demo, capsys, monkeypatch):
    def research(tools, variables):
        assert "large staged log" in variables["topic"]
        assert "binary mode" in tools["read_skill"]("log-tail")
        return submit({"note": {"title": "Logs", "takeaway": "Read a slice."}})

    for _ in range(2):
        demo("harness_run", research)
        assert "exported 1 RL step" in capsys.readouterr().out
    monkeypatch.setenv("SKILLS_DIR", "missing")
    with pytest.raises(ValueError, match="SKILLS_DIR"):
        demo("harness_run", research)


def test_memory_demo_never_purges_an_earlier_note(demo, tmp_path, capsys):
    store = MemoryStore(tmp_path / "memory.db", index_origins=True)
    prior = store.add("An earlier note.", provenance="inferred", origin="earlier")
    new = []

    def remember(tools, _variables):
        hit = json.loads(tools["memory_search"]("sandbox"))[0]
        assert json.loads(tools["memory_get"](hit["id"]))["provenance"] == "observed"
        new.append(tools["memory_note"]("A new note.").removeprefix("Noted: "))
        return submit({"answer": "Deno"})

    consolidate = submit({"proposals": {"proposals": []}})
    demo("memory_run", remember, consolidate)
    assert len(new) == 1 and store.purged(new[0]) is not None
    demo("memory_run", submit({"answer": "Deno"}), consolidate)
    assert store.get(prior.id).text == prior.text
    assert "  error:" not in capsys.readouterr().out
    assert len(group_by_run(load_events("memory_run.jsonl"))) == 2


def test_large_log_is_staged_and_removed(demo):
    def inspect(_tools, variables):
        assert variables["log"].startswith("/sandbox/")
        return submit({"answer": "Rollback"})

    _, grants = demo("large_text_run", inspect)
    assert len(grants) == 1 and not Path(grants[0]).exists()


def test_command_runner_wraps_docker_and_reports_output(demo, monkeypatch, capsys):
    from examples import command_runner

    called = []

    def docker(argv, **kwargs):
        called.append(argv)
        return subprocess.CompletedProcess(argv, 0, stdout="42", stderr="")

    monkeypatch.setattr(command_runner, "subprocess", SimpleNamespace(run=docker))

    def inspect(tools, _variables):
        result = tools["run_command"](command="find . -name '*.py' | wc -l")
        return submit({"answer": result["stdout"]})

    demo("command_runner", inspect)
    assert "42" in capsys.readouterr().out
    argv, = called
    assert argv[:3] == ["docker", "run", "--rm"]
    assert "--network=none" in argv and "--read-only" in argv
    assert argv[argv.index("-v") + 1].endswith(":/work:ro")


def test_in_process_delegation_links_a_child_trace(demo, capsys):
    demo("harness_local_run", submit({"finding": {"summary": "The rollback worked."}}))
    out = capsys.readouterr().out
    assert "The rollback worked." in out
    trace, = Path("traces").glob("child-*.jsonl")
    assert trace.name in out
    assert set(group_by_run(load_events(str(trace)))) == {trace.stem}


def test_serve_example_emits_one_json_pointer(tmp_path):
    proc = subprocess.run(
        [sys.executable, "-m", "examples.harness_serve", str(tmp_path)],
        cwd=ROOT, input="hello", capture_output=True, text=True, timeout=30, check=True,
    )
    pointer = json.loads(proc.stdout)
    assert "5 chars" in pointer["artifact"]
    assert (tmp_path / pointer["run_id"]).is_dir()
