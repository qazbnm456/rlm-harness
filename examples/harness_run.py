"""Example: RLM-as-Harness, intercepted sub-LM + skills tools + traced run.

This runs a research task with three additions.

- a local/base model wrapped via intercept_sub_lm (validate + post-process),
- a Skills directory whose catalog is injected into the prompt (discovery="inject") with
  read_skill for just-in-time bodies,
- the whole run recorded to JSONL, then exported as an RL dataset.

Configure both roles as in examples/README.md and run `uv run python -m examples.harness_run`.
The bundled example uses examples/skills. To use your own trusted notes set SKILLS_DIR
and set RESEARCH_TOPIC to a question those notes answer.
"""

from __future__ import annotations

import asyncio
import os
from pathlib import Path
from uuid import uuid4

from pydantic import BaseModel, Field

from rlm_harness import (
    RLMConfig,
    RLMTask,
    TraceRecorder,
    configure,
    export_rl,
    get_sub_lm,
    group_by_run,
    intercept_sub_lm,
    load_events,
    load_skills_as_tools,
    render_skills_manifest,
)


class Note(BaseModel):
    title: str = Field(..., description="Short note title.")
    takeaway: str = Field(..., description="the key takeaway, one line")


def _non_empty(text: str):
    return None if text.strip() else "empty response"


_INSTRUCTIONS = (
    "You are a research assistant. The <available_skills> catalog above lists the reference "
    "notes; pull the relevant one with read_skill(name), then emit a Note JSON."
)


class Research(RLMTask):
    signature = "topic: str -> note: Note"
    output_field = "note"
    output_model = Note
    instructions = _INSTRUCTIONS

    def __init__(self, skills_dir: str, **kw):
        manifest = render_skills_manifest(skills_dir, header="<available_skills>")
        if not manifest:
            raise ValueError(f"No skills in {skills_dir!r}. Set SKILLS_DIR to a folder of notes.")
        # The prompt carries only the catalog. read_skill(name) loads the chosen note.
        self.instructions = f"{manifest}\n</available_skills>\n\n{_INSTRUCTIONS}"
        kw.setdefault("tools", load_skills_as_tools(skills_dir, discovery="inject"))
        super().__init__(**kw)


async def main() -> None:
    configure(RLMConfig.from_env())

    # Intercept the configured sub-model: trace every escalation + validate/post-process.
    # get_sub_lm() returns the sub-LM configure() built (with the right base_url/provider/
    # max_tokens): wrap THAT rather than reconstructing a dspy.LM that could drift from it.
    base_sub = get_sub_lm()
    intercepted_sub = intercept_sub_lm(
        base_sub, validators=[_non_empty], postprocessors=[str.strip], name="local-sub"
    )

    task = Research(
        skills_dir=os.getenv("SKILLS_DIR") or str(Path(__file__).with_name("skills")),
        sub_lm=intercepted_sub,
    )

    trace_path = "./traces/run.jsonl"
    run_id = f"research-{uuid4().hex}"
    topic = os.getenv("RESEARCH_TOPIC") or "How should I read the end of a large staged log?"
    with TraceRecorder(trace_path, run_id=run_id, meta={"task": "research"}):
        note = await task.arun(topic=topic)
    print(note.model_dump_json(indent=2))

    # The same trace doubles as an Agentic-RL dataset source.
    runs = group_by_run(load_events(trace_path, run_id=run_id))
    rl_records = export_rl(runs)
    print(f"exported {len(rl_records)} RL step records")


if __name__ == "__main__":
    asyncio.run(main())
