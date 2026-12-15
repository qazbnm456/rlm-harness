"""Contract test: PIN the cross-project surface a consumer builds on, so a change that would
silently break a downstream reader (a consumer's report renderer + RL export, a trajectory-replay
UI, a future RL trainer) fails HERE, in rlm-harness's own suite, instead of in the consumer with no
clue why.

Three frozen things (see docs/INVARIANTS.md "The trace is a VERSIONED wire format"):
  1. the trace SCHEMA + every EVENT_* type string (a CLOSED set, asserted below),
  2. the recorded-event ENVELOPE shape,
  3. the dataset-exporter RECORD shapes (export_actions / export_sft_turns / export_rl / run_label_bundle),
plus the public ``__all__`` surface a consumer imports. ADDITIVE change is fine (a new optional
payload field, a new ``__all__`` entry); removing / renaming / re-typing any of these is a BREAK:
bump SCHEMA (``v2`` since 1.17.0, so ``v3`` next) with a migration instead of editing this test to
be green. 1.17.0 is the one release that did it, for one key; see ``trace.SCHEMA``.
"""

import json

import rlm_harness
from rlm_harness import trace as T
from rlm_harness.dataset import export_actions, export_rl, export_sft_turns, run_label_bundle


def test_schema_id_is_v2_and_frozen_there():
    """The format version, which moved ONCE: `v1` from 1.0.0 to 1.16.0, `v2` from 1.17.0.

    The bump is not cosmetic and not a convenience. 1.17.0 removed the `api_rounds` key from a
    `run_end.payload.usage` call entry, where it shipped in 1.11.0 as an announced field the kit
    set itself, so v1's additive-only rule covered it; see `trace.SCHEMA` for the mechanism that
    forced the removal and `docs/CONVENTIONS.md` for why a break here is a `v2` migration rather
    than a SemVer major. Nothing else in the format changed.

    It does not move again without the same ceremony: a reader keys on this string, so the value
    is the contract and this assertion is the thing that makes a third version a visible diff.
    """
    assert T.SCHEMA == "rlm-harness/trace/v2"


def test_the_event_type_SET_is_closed(monkeypatch):
    """The COUNT is pinned, not just each value, and this test has to FAIL when one is added.

    `test_event_type_strings_are_frozen` below names all eight constants and asserts their values,
    which catches a rename or a re-spelling and catches NOTHING about a NINTH arriving: adding
    `EVENT_FOO = "foo"` to `trace.py` passed the whole suite, measured. That gap mattered because
    three documents counted "seven" and one of them cited this file as the reason the number was safe
    to quote. **A test mentioning a number is not a pin; it has to go red when the number moves.**

    So this is deliberately the strict shape `RUN_FACT_KEYS` already uses: a closed set, asserted
    exactly. The format is additive-only, so a NEW event type is a legitimate change rather than a
    defect, and the one-line edit here is the point: every downstream reader has to learn the new
    type, so adding one should cost a visible diff to a contract test rather than passing silently.
    """
    declared = {n for n in dir(T) if n.startswith("EVENT_")}
    assert declared == {
        "EVENT_RUN_START",
        "EVENT_MAIN_STEP",
        # 1.19.0: an optimizer's text was loaded over the shipped instructions for this run, so
        # every later reading of the trace is otherwise on a false premise about the prompt.
        "EVENT_COMPILED_INSTRUCTIONS",
        "EVENT_SUB_CALL",
        "EVENT_TOOL_CALL",
        "EVENT_FINAL",
        "EVENT_RESULT",
        "EVENT_RUN_END",
        "EVENT_API_ROUNDS",
        # 1.25.0: what each planner call was SHOWN (once per trajectory), and the extract fallback
        # call that used to leave no record, so `export_sft_turns(render="adapter")` can rebuild the
        # exact request instead of a converter inventing a chat format the model is never served.
        "EVENT_RLM_SETUP",
        "EVENT_EXTRACT",
        # 2.1.0: the task's history policy failed, recorded before the run ends without a retry.
        "EVENT_VIEW_ERROR",
        # 2.2.0: an actor changed, repaired, judged or rejected the model's output, or checked for it.
        "EVENT_CORRECTION",
        "EVENT_CORRECTION_CHECK",
        # 2.5.0: each finished iteration, live, while the run is in flight.
        "EVENT_TURN_OUTPUT",
    }


def test_RLMTask_declaration_fields_are_frozen():
    """`docs/CONVENTIONS.md` calls these part of the frozen surface and names this file as the
    pin. It was not one: a consumer subclasses `RLMTask` and sets these by name, so renaming or
    dropping one is a downstream break that nothing here would have caught.

    A new field is additive and passes, the same way a new `__all__` entry does.
    """
    from rlm_harness import RLMTask

    for field in ("signature", "output_field", "output_model", "instructions",
                  "compiled_instructions", "tools"):
        assert hasattr(RLMTask, field), f"RLMTask.{field} is part of the frozen surface"
    # The constructor keywords a consumer passes, same contract.
    import inspect

    params = set(inspect.signature(RLMTask.__init__).parameters)
    assert {"config", "sub_lm", "max_retries", "interpreter", "cancel_event", "tools",
            "compiled_instructions", "run_tag"} <= params, params


def test_event_type_strings_are_frozen():
    # downstream readers key on these literal STRINGS, not the constant names, so pin the values.
    assert (
        T.EVENT_RUN_START,
        T.EVENT_MAIN_STEP,
        T.EVENT_SUB_CALL,
        T.EVENT_TOOL_CALL,
        T.EVENT_FINAL,
        T.EVENT_RESULT,
        T.EVENT_RUN_END,
        T.EVENT_API_ROUNDS,
        T.EVENT_COMPILED_INSTRUCTIONS,
        T.EVENT_RLM_SETUP,
        T.EVENT_EXTRACT,
        T.EVENT_VIEW_ERROR,
        T.EVENT_CORRECTION,
        T.EVENT_CORRECTION_CHECK,
        T.EVENT_TURN_OUTPUT,
    ) == ("run_start", "main_step", "sub_call", "tool_call", "final", "result", "run_end",
          "api_rounds", "compiled_instructions", "rlm_setup", "extract", "view_error", "correction",
          "correction_check", "turn_output")


def test_a_v1_trace_still_reads_because_nothing_validates_the_schema(tmp_path):
    """The v2 bump must not strand a v1 corpus, and nine consumers have one.

    `SCHEMA` is written at `TraceRecorder.record` and read back nowhere in the kit, which is what
    makes the bump cheap: `load_events` and `group_by_run` pass a v1 envelope through untouched.
    That is a property worth pinning rather than assuming, because the obvious "improvement" after
    a version bump is to start validating the string, and that would break every older file in
    place. A consumer that validates it should accept both.
    """
    path = tmp_path / "v1.jsonl"
    # Deliberately the OLD version, and deliberately not swept with the rest of the suite.
    old = {"schema": "rlm-harness/trace/v1", "run_id": "old-run", "step_id": 0, "ts": 1.0,
           "type": T.EVENT_RUN_START, "payload": {"meta": {}}}
    path.write_text(json.dumps(old) + "\n", encoding="utf-8")

    events = T.load_events(str(path))
    assert [e["schema"] for e in events] == ["rlm-harness/trace/v1"], "a v1 trace stopped loading"
    assert T.group_by_run(events) == {"old-run": events}
    # ...and filtering by run_id still works on it, which is the one argument `load_events` takes.
    assert T.load_events(str(path), run_id="old-run") == events
    assert T.load_events(str(path), run_id="other") == []


def test_recorded_event_envelope_shape(tmp_path):
    # every event a recorder emits is exactly this envelope (replay + dataset readers depend on it).
    with T.TraceRecorder(str(tmp_path / "t.jsonl"), run_id="r1", clock=lambda: 1.0) as rec:
        ev = rec.record(T.EVENT_TOOL_CALL, {"tool": "x"})
    assert set(ev) == {"schema", "run_id", "step_id", "ts", "type", "payload"}
    assert ev["schema"] == "rlm-harness/trace/v2" and ev["run_id"] == "r1"
    assert ev["type"] == "tool_call" and ev["payload"] == {"tool": "x"}
    assert isinstance(ev["step_id"], int)


def _synthetic_run() -> dict:
    """A minimal but complete run, grouped as the exporters expect ({run_id: [events]}): run_start
    (meta = the initial state an RLM trajectory otherwise lacks) + a planner turn + a tool call + a
    sub-LM escalation. Events carry only the keys the exporters read (type/step_id/payload)."""
    return {
        "r": [
            {"type": "run_start", "step_id": 0,
             "payload": {"meta": {"source": "S", "instructions": "I"}}},
            {"type": "main_step", "step_id": 1,
             "payload": {"turn": 0, "reasoning": "why", "code": "x=1", "output": "ok"}},
            {"type": "tool_call", "step_id": 2,
             "payload": {"tool": "gen", "args": {"spec": "..."}, "ok": True, "raw": "yaml", "errors": []}},
            {"type": "sub_call", "step_id": 3,
             "payload": {"model": "m", "input": "q", "processed": "a"}},
        ]
    }


def test_export_actions_record_shape():
    recs = export_actions(_synthetic_run())
    assert [r["kind"] for r in recs] == ["planner", "tool", "sub"]   # one per action event, step order
    for r in recs:
        assert {"run_id", "state", "kind", "action", "outcome", "reward"} <= set(r)
        assert isinstance(r["state"], list)
        assert r["reward"] is None                                   # reward-free: a HOOK, not computed
    planner, tool, sub = recs
    assert {"reasoning", "code"} <= set(planner["action"])
    assert tool["tool"] == "gen" and {"ok", "output", "errors"} <= set(tool["outcome"])
    assert sub["model"] == "m"


def test_export_sft_turns_record_shape():
    recs = export_sft_turns(_synthetic_run())
    assert len(recs) == 1                                            # one sample per ROOT turn
    r = recs[0]
    assert {"run_id", "turn", "input", "output"} <= set(r)
    # input is SEEDED with the run_start meta (the "first user input" an RLM trace otherwise lacks)
    assert r["input"]["initial"] == {"source": "S", "instructions": "I"}
    assert isinstance(r["input"]["history"], list)
    assert {"reasoning", "code"} <= set(r["output"])


def test_export_rl_record_shape():
    recs = export_rl(_synthetic_run())
    assert len(recs) == 1
    r = recs[0]
    assert {"run_id", "turn", "state", "action", "outcome", "reward"} <= set(r)
    assert {"code", "reasoning"} <= set(r["action"])
    assert r["reward"] is None                                       # reward-free


def test_run_label_bundle_shape():
    # per-run LABEL surfaces a trainer reads BESIDE the reward-free records: {surface: {run_id: dict}}.
    # ADDITIVE to v1: a consumer's trainer keys on this exact bundle shape, so pin it.
    bundle = run_label_bundle(_synthetic_run(), labels=lambda ev: {"n": len(ev)})
    assert bundle == {"labels": {"r": {"n": 4}}}


def test_the_1_6_0_payload_additions_are_all_OPTIONAL():
    """`rlm_harness` on run_start, `duration_s` on tool_call, `exec_duration_s` on main_step are
    ADDITIVE within v1, which only holds if a reader that has never seen them still works. Pinned
    by reading a trace shaped like one written BEFORE they existed: every exporter must produce the
    same records it always did. A future change that starts REQUIRING one of these keys goes red
    here, which is the moment it would otherwise start breaking nine consumers' stored corpora."""
    legacy = _synthetic_run()          # payloads carry none of the three
    for events in legacy.values():
        for e in events:
            assert "duration_s" not in (e["payload"] or {})
            assert "exec_duration_s" not in (e["payload"] or {})
            assert "rlm_harness" not in (e["payload"] or {})

    # the exporters and metrics all still resolve
    assert len(export_actions(legacy)) == 3
    assert len(export_sft_turns(legacy)) == 1
    assert len(export_rl(legacy)) == 1

    from rlm_harness.metrics import compute_tool_waste

    waste = compute_tool_waste(next(iter(legacy.values())))
    assert waste["gen"].calls == 1
    # ...and the un-measurable cost reports as UNKNOWN, never as free
    assert waste["gen"].total_seconds is None
    assert waste["gen"].wasted_seconds is None


def test_public_surface_includes_the_consumer_contract():
    # the load-bearing names a consumer imports: a representative subset, not the whole list (which
    # may GROW). Removing any breaks a downstream consumer / its UI / the trainer.
    must_export = {
        "RLMTask", "RLMConfig", "configure", "get_config", "RLMTaskError", "short_error",
        "intercept_sub_lm", "model_as_tool", "get_sub_lm", "load_skills_as_tools",
        "TraceRecorder", "current_recorder", "record_tool_call", "load_events", "group_by_run",
        "export_sft_turns", "export_rl", "export_actions", "run_label_bundle",
        "export_counterfactual_extracts",
        # REPL-safety rules a CONSUMER needs when it builds its own tools (1.1.0). Listed here
        # DELIBERATELY: the assertion below is a SUBSET check, so a new __all__ entry passes on
        # its own: being in `must_export` is what makes an accidental removal go red.
        "is_valid_tool_name", "sanitize_tool_name", "unique_tool_names",
        # the budget READERS (1.13.0). A consumer calls these to put the budget in its `run_start`
        # meta, which is the only copy that survives a run killed before `run_end` is written.
        # Removing either sends it back to importing a private name or keeping a second key list.
        "applied_lm_budget", "applied_thinking_budget",
        # the generic rubric-fact surface (1.8.0): a consumer's lens imports RUN_FACT_KEYS
        # instead of hand-copying names, so removing either is a downstream break
        "compute_run_facts", "compute_run_facts_by_run", "RUN_FACT_KEYS",
        "signature_from_json_schema",
        # reward-free rubric primitives (opaque category)
        "Criterion", "RubricCriteria", "CriterionFact",
        "rubric_to_meta", "rubric_from_meta", "validate_rubric", "criteria_facts",
        # trace contract constants. A consumer reads a trace against these, not raw strings
        "EVENT_RUN_START", "EVENT_MAIN_STEP", "EVENT_SUB_CALL", "EVENT_TOOL_CALL",
        "EVENT_FINAL", "EVENT_RESULT", "EVENT_RUN_END", "EVENT_API_ROUNDS",
        "EVENT_RLM_SETUP", "EVENT_EXTRACT",
        # the provenance-typed memory (1.21.0): a consumer builds its store and tools on these
        "MemoryStore", "MemoryItem", "MemoryUnavailable", "PROVENANCES",
        "MemoryLabels", "PurgeRecord", "LABEL_KINDS", "LABEL_PROVENANCES", "SHORT_LIMIT",
        "distill_pending", "DistillReport", "DistillLongItem", "SummariseShort", "run_step",
        "subprocess_step_runner", "align_pending", "AlignReport", "AlignEntities", "EntityMerges",
        "Topic", "TopicSuggestion", "TopicGraph", "suggest_topics", "topic_graph", "organize_pending",
        "OrganizeReport", "OrganiseBatch", "OrganisePlan",
        "render_run", "run_sources", "RunSource", "consolidate_run", "ConsolidateReport",
        "ConsolidateRun", "MemoryProposal", "MemoryProposals", "MemoryUse", "compute_memory_use",
        "compute_memory_use_by_run", "fold_name", "StepNotCounted",
    }
    assert must_export <= set(rlm_harness.__all__)
    # ...and each is actually REACHABLE. `__all__` membership alone would pass for a name with
    # no binding behind it: a real hazard here, since several are lazy `__getattr__` exports.
    for name in must_export:
        assert getattr(rlm_harness, name, None) is not None, f"{name} is in __all__ but unbound"


def test_run_fact_keys_are_a_CLOSED_set_pinned_here():
    """`RUN_FACT_KEYS` is the mechanism, not a docstring promise.

    1.8.0 deleted a proposed runtime "refuse a reward-ish key" check because it would have been dead
    code: the kit writes these keys itself, so there is no caller-supplied name to refuse. What
    replaces it is this: the set is CLOSED and pinned HERE, so a new key cannot reach a consumer's
    dataset without a diff to a SemVer-governed public name that a reviewer sees. That matters most
    for a key shaped like a score: everything in this set is a count, a rate, a duration or a
    boolean, and the moment one is not, this test is where it surfaces.

    A `must_export` entry alone would not do it: that assertion is a SUBSET check, so an ADDED key
    passes on its own."""
    from rlm_harness import RUN_FACT_KEYS, compute_run_facts

    assert RUN_FACT_KEYS == (
        "main_steps", "tool_calls", "sub_calls", "tool_call_rate", "sub_call_rate",
        "tool_declines", "tool_endpoint_errors", "tool_circuit_breaks",
        # 1.24.0: `tool_unknown`, the calls whose writer declared no outcome. A count, not a
        # score, and it rides ALONGSIDE the four outcomes rather than joining them: non-zero makes
        # `tool_declines` and the rest a subset of `tool_calls`. See `trace.payload_cause`.
        "tool_wasted_seconds", "tool_total_seconds", "tool_ok", "tool_unknown",
        "tool_measured_calls", "fence_refused_turns", "budget_exhausted",
    )
    # ...and what is EMITTED is exactly that set, in that order. The constant is not decorative.
    assert tuple(compute_run_facts([])) == RUN_FACT_KEYS
