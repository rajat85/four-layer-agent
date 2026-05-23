"""Decision layer: choose one MCP tool call or produce the final answer."""

from __future__ import annotations

import json

from llm_gatewayV3.client import LLM
from pop_dump import PopDumper
from pydantic import ValidationError
from schemas import DecisionInput, DecisionOutput


DECISION_SYSTEM = """You are the Decision layer in a four-layer agent.
Choose exactly one next step: either call one MCP tool or provide the final
answer. The Action layer is the only component that executes tools.
You receive the current goal, relevant memory, compact history, and any attached
artifact text needed for that goal.

Available tool argument shape:
- web_search: {"name":"web_search","web_search":{"query":"...","max_results":5}}
- fetch_url: {"name":"fetch_url","fetch_url":{"url":"https://...","timeout":20}}
- get_time: {"name":"get_time","get_time":{"timezone":"America/Los_Angeles"}}
- currency_convert: {"name":"currency_convert","currency_convert":{"amount":100,"from_currency":"USD","to_currency":"INR"}}
- read_file: {"name":"read_file","read_file":{"path":"notes.txt"}}
- list_dir: {"name":"list_dir","list_dir":{"path":"."}}
- create_file: {"name":"create_file","create_file":{"path":"notes.txt","content":"..."}}
- update_file: {"name":"update_file","update_file":{"path":"notes.txt","content":"..."}}
- edit_file: {"name":"edit_file","edit_file":{"path":"notes.txt","find":"old","replace":"new","replace_all":false}}

Decision policy:
- Use memory directly when it answers the query.
- If attached_artifacts contains the needed evidence, use it before calling tools.
- For biography pages, treat "Born" and "Died" rows or parenthetical life dates
  in attached artifact text as authoritative. Never say someone is alive when
  the artifact says "Died" or shows a death date.
- When asked for contributions to a specific field, use evidence from that
  field's sections and concepts rather than a broad "Known for" list.
- For store_memory requests, final-answer an acknowledgement after memory has stored the fact.
- For current time/date, use get_time.
- For currency conversion, use currency_convert.
- For file requests, use the file tools.
- For web questions, start with web_search. Fetch a URL only if snippets are not enough
  or the user asks for page-specific detail.
- If the user asks to "read" the top N search results, you must call fetch_url
  for those result URLs before producing the final synthesis.
- For weather-specific questions, if search snippets only show forecast-source links
  and do not include the requested day's conditions, fetch a forecast result URL
  before answering.
- If a fetched weather page does not contain the requested day's conditions,
  try another text-friendly forecast source from search results before giving up.
- After a successful tool observation gives enough evidence, produce the final answer.
- Do not call tools just to polish wording.
- If max_iterations is near, return the best supported final answer.
Return only JSON conforming to the schema.
"""


class DecisionLayer:
    def __init__(self, llm: LLM | None = None, pop: PopDumper | None = None):
        self.llm = llm or LLM()
        self.pop = pop

    def run(self, payload: DecisionInput, *, run_id: str | None = None) -> DecisionOutput:
        schema = DecisionOutput.model_json_schema()
        user_content = payload.model_dump_json()
        last_error = None
        for _ in range(2):
            result = self.llm.chat(
                messages=[{"role": "user", "content": user_content}],
                system=DECISION_SYSTEM,
                temperature=0,
                max_tokens=1300,
                response_format={
                    "type": "json_schema",
                    "name": "decision_output",
                    "schema": schema,
                    "strict": False,
                },
                auto_route="decision",
            )
            parsed = result.get("parsed") or json.loads(result["text"])
            try:
                output = DecisionOutput.model_validate(parsed)
                if self.pop:
                    self.pop.dump(
                        run_id=run_id,
                        layer="decision",
                        call="run",
                        iteration=int(payload.iteration),
                        system=DECISION_SYSTEM,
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
                        "instruction": "Return corrected JSON matching the schema. "
                        "For tool actions, supply exactly one typed argument field matching tool_request.name.",
                    }
                )
        raise last_error
