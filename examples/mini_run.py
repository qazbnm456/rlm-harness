"""Minimal real end-to-end RLM run: verifies the aforward() path with a live model.

Self-contained: configures from RLM_* env, runs one tiny task through a real
dspy.RLM (real Deno sandbox + real model), records the trajectory, and prints
both the validated result and a trajectory summary so we can confirm the live
shape matches what trace.py expects.

Choose both roles as in examples/README.md, then run `uv run python -m examples.mini_run`.
Community routes use the vendor login. API routes need their own credentials.
"""

from __future__ import annotations

import asyncio
import json
from uuid import uuid4

from pydantic import BaseModel, Field

from rlm_harness import (
    RLMConfig,
    RLMTask,
    TraceRecorder,
    configure,
    export_rl,
    group_by_run,
    load_events,
)


class Summary(BaseModel):
    title: str = Field(..., description="a short title")
    gist: str = Field(..., description="one short sentence")


class Summarize(RLMTask):
    signature = "document: str -> summary: Summary"
    output_field = "summary"
    output_model = Summary
    instructions = (
        "Read the document and return a Summary JSON (a title and a one-sentence gist). "
        "Keep it short."
    )


async def main() -> None:
    cfg = configure(RLMConfig.from_env())
    print(f"main={cfg.main_model} sub={cfg.sub_model} interpreter={cfg.interpreter}")

    # max_retries defaults to one whole RLM attempt. max_iterations bounds the loop inside it.
    task = Summarize()

    trace_path = "./traces/mini_run.jsonl"
    document = (
        "Recursive Language Models treat unbounded context as a variable in a sandboxed "
        "REPL and recursively call sub-models over it, instead of stuffing everything into "
        "one prompt."
    )
    run_id = f"mini-{uuid4().hex}"
    with TraceRecorder(trace_path, run_id=run_id, meta={"task": "summarize"}):
        result = await task.arun(document=document)

    print("\n=== RESULT ===")
    print(result.model_dump_json(indent=2))

    events = load_events(trace_path, run_id=run_id)
    kinds: dict[str, int] = {}
    for e in events:
        kinds[e["type"]] = kinds.get(e["type"], 0) + 1
    print("\n=== TRACE EVENT COUNTS ===")
    print(json.dumps(kinds, indent=2))

    rl = export_rl(group_by_run(events))
    print(f"\nexported {len(rl)} RL step records from the live trajectory")


if __name__ == "__main__":
    asyncio.run(main())
