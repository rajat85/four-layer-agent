"""Perception layer: turn the raw user query into a typed task frame."""

from __future__ import annotations

import json

from llm_gatewayV3.client import LLM
from pop_dump import PopDumper
from pydantic import ValidationError
from schemas import Observation, PerceptionInput, PerceptionObserveInput, PerceptionOutput


PERCEPTION_SYSTEM = """You are the Perception layer in a four-layer agent.
Extract only task-facing structure from the user's query. Do not answer the
query. Classify the intent, identify entities and constraints, and state whether
tools or durable memory are likely needed.

Use intent rules:
- store_memory: the user asks the agent to remember, record, save, or keep a fact.
- recall_memory: the user asks about a fact likely saved in earlier runs.
- time_lookup: asks for current time/date in a timezone.
- currency_lookup: asks for currency conversion or exchange value.
- file_operation: asks to create, read, list, update, or edit sandbox files.
- research: requires web search or web page fetching.
- answer_question: can likely be answered directly or from memory.
- mixed: combines several of the above.
"""

OBSERVE_SYSTEM = """You are the Perception observation layer in a Session 6 agent.
Given the user's query, memory hits, typed loop history, and prior goals, return
the current goals.

Rules:
- If prior_goals is empty, create one or more short imperative goals needed to answer the query.
- Preserve stable goal ids from prior_goals when carrying them forward.
- Mark a goal done only when the history contains an answer or action result that satisfies it.
- If a goal needs a stored artifact payload, set attach_artifact_id to that artifact id.
- Do not answer the user. Return only JSON matching the Observation schema.
"""


class PerceptionLayer:
    def __init__(self, llm: LLM | None = None, pop: PopDumper | None = None):
        self.llm = llm or LLM()
        self.pop = pop

    def run(self, payload: PerceptionInput, *, run_id: str | None = None, iteration: int = 1) -> PerceptionOutput:
        schema = PerceptionOutput.model_json_schema()
        user_content = payload.model_dump_json()
        last_error = None
        for _ in range(2):
            result = self.llm.chat(
                messages=[{"role": "user", "content": user_content}],
                system=PERCEPTION_SYSTEM,
                temperature=0,
                max_tokens=700,
                response_format={
                    "type": "json_schema",
                    "name": "perception_output",
                    "schema": schema,
                    "strict": False,
                },
                auto_route="perception",
            )
            parsed = result.get("parsed") or json.loads(result["text"])
            try:
                output = PerceptionOutput.model_validate(parsed)
                if self.pop:
                    self.pop.dump(
                        run_id=run_id,
                        layer="perception",
                        call="run",
                        iteration=iteration,
                        system=PERCEPTION_SYSTEM,
                        user_content=user_content,
                        raw_response=result,
                        parsed=output.model_dump(mode="json"),
                    )
                return output
            except ValidationError as exc:
                last_error = exc
                user_content = json.dumps(
                    {
                        "original_input": payload.model_dump(mode="json"),
                        "invalid_output": parsed,
                        "validation_error": str(exc),
                        "instruction": "Return corrected JSON matching the schema.",
                    }
                )
        raise last_error

    def observe(self, payload: PerceptionObserveInput, *, run_id: str | None = None, iteration: int = 1) -> Observation:
        schema = Observation.model_json_schema()
        user_content = payload.model_dump_json()
        last_error = None
        for _ in range(2):
            result = self.llm.chat(
                messages=[{"role": "user", "content": user_content}],
                system=OBSERVE_SYSTEM,
                temperature=0,
                max_tokens=900,
                response_format={
                    "type": "json_schema",
                    "name": "observation",
                    "schema": schema,
                    "strict": False,
                },
                auto_route="perception",
            )
            parsed = result.get("parsed") or json.loads(result["text"])
            try:
                output = Observation.model_validate(parsed)
                if self.pop:
                    self.pop.dump(
                        run_id=run_id,
                        layer="perception",
                        call="observe",
                        iteration=iteration,
                        system=OBSERVE_SYSTEM,
                        user_content=user_content,
                        raw_response=result,
                        parsed=output.model_dump(mode="json"),
                    )
                return output
            except ValidationError as exc:
                last_error = exc
                user_content = json.dumps(
                    {
                        "original_input": payload.model_dump(mode="json"),
                        "invalid_output": parsed,
                        "validation_error": str(exc),
                        "instruction": "Return corrected JSON matching the Observation schema.",
                    }
                )
        raise last_error
