"""Run a small RLM task using the local Codex CLI for both roles.

Read rlm_harness/community/README.md first. This consumes plan usage. Install Codex and Deno,
run `codex login` with ChatGPT, and choose a model available on your plan. For example:

    CODEX_MODEL=gpt-6.3-astra uv run python -m examples.codex_lm

The route checks included usage and the credit balance on every call. These checks cannot
reserve quota. No API key is needed. Use examples.mini_run for RLM_* configuration.
"""

from __future__ import annotations

import asyncio
import os
from uuid import uuid4

from pydantic import BaseModel, Field

from rlm_harness import RLMConfig, RLMTask, TraceRecorder, configure


class Summary(BaseModel):
    title: str = Field(..., description="a short title")
    gist: str = Field(..., description="one short sentence")


class Summarize(RLMTask):
    signature = "document: str -> summary: Summary"
    output_field = "summary"
    output_model = Summary
    instructions = "Read the document and return a short title and a one-sentence gist."


async def main() -> None:
    model_id = os.environ.get("CODEX_MODEL", "").strip()
    if not model_id or model_id.startswith("codex/"):
        raise SystemExit("Set CODEX_MODEL to an ID on your plan, without the codex/ prefix.")
    model = f"codex/{model_id}"
    # Keep both roles on the subscription. max_llm_calls limits subcalls, not planner turns.
    cfg = configure(RLMConfig(main_model=model, sub_model=model, max_iterations=3, max_llm_calls=1))
    print(f"main={cfg.main_model} sub={cfg.sub_model} interpreter={cfg.interpreter}")

    document = (
        "Recursive Language Models treat unbounded context as a variable in a sandboxed "
        "REPL and recursively call sub-models over it, instead of stuffing everything into "
        "one prompt."
    )
    with TraceRecorder("./traces/codex_lm.jsonl", run_id=f"codex-{uuid4().hex}"):
        result = await Summarize().arun(document=document)

    print("\n=== RESULT ===")
    print(result.model_dump_json(indent=2))


if __name__ == "__main__":
    asyncio.run(main())
