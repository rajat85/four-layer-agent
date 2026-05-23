"""Durable memory layer backed by state/memory.json."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from llm_gatewayV3.client import LLM
from pydantic import ValidationError
from schemas import (
    ActionOutput,
    HistoryItem,
    MemoryFact,
    MemoryInput,
    MemoryItem,
    MemoryOutput,
    MemoryStore,
    PerceptionOutput,
)


MEMORY_SYSTEM = """You are the Memory layer in a four-layer agent.
Given the perception output, durable facts, memory items, and action history,
return relevant facts/items for the current query and any new durable facts the
user explicitly asked the agent to remember.

Rules:
- Store only durable user-provided facts or durable facts explicitly requested.
- Do not store transient web-search observations unless the user asks to save them.
- Use tool_outcome memory items as descriptors/handles for prior tool results.
- For recall questions, mark answerable_from_memory true only when relevant facts
  are sufficient to answer.
- Return only JSON conforming to the schema.
"""


class MemoryLayer:
    def __init__(self, state_dir: str | Path = "state", llm: LLM | None = None):
        self.state_dir = Path(state_dir)
        self.path = self.state_dir / "memory.json"
        self.llm = llm or LLM()

    def load(self) -> MemoryStore:
        if not self.path.exists():
            return MemoryStore()
        data = json.loads(self.path.read_text(encoding="utf-8"))
        return MemoryStore.model_validate(data)

    def save(self, store: MemoryStore) -> None:
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.path.write_text(store.model_dump_json(indent=2), encoding="utf-8")

    def clear(self) -> None:
        if self.path.exists():
            self.path.unlink()

    def remember(
        self,
        query: str,
        *,
        perception: PerceptionOutput,
        source: str,
        run_id: str,
    ) -> MemoryOutput:
        """Initial durable-memory pass for user-provided facts/preferences."""

        store = self.load()
        return self.run(
            MemoryInput(
                query=query,
                perception=perception,
                stored_facts=store.facts,
                stored_items=store.items,
                iteration=1,
            )
        )

    def read(
        self,
        query: str,
        *,
        perception: PerceptionOutput,
        action_history: list[ActionOutput],
        history: list[HistoryItem],
        iteration: int,
    ) -> MemoryOutput:
        store = self.load()
        return self.run(
            MemoryInput(
                query=query,
                perception=perception,
                stored_facts=store.facts,
                stored_items=store.items,
                action_history=action_history,
                history=history,
                iteration=iteration,
            )
        )

    def record_outcome(
        self,
        *,
        query: str,
        action_output: ActionOutput,
        run_id: str,
        goal_id: str | None = None,
    ) -> MemoryItem:
        """Persist a compact descriptor for a tool outcome after Action runs."""

        store = self.load()
        basis = (
            f"{run_id}|{action_output.iteration}|{action_output.request.name}|"
            f"{action_output.artifact_id or action_output.observation[:200]}"
        )
        item_id = hashlib.sha1(basis.encode("utf-8")).hexdigest()[:12]
        descriptor = action_output.descriptor or self._short_descriptor(action_output.observation)
        item = MemoryItem(
            id=item_id,
            kind="tool_outcome",
            keywords=[action_output.request.name, *self._keywords(query)],
            descriptor=descriptor,
            value={
                "query": query,
                "tool_name": action_output.request.name,
                "tool_arguments": action_output.request.mcp_arguments(),
                "result_kind": action_output.result.kind,
                "iteration": action_output.iteration,
                "observation": action_output.observation,
            },
            artifact_id=action_output.artifact_id,
            source="action",
            run_id=run_id,
            goal_id=goal_id,
            confidence=1.0,
        )
        store.items.append(item)
        self.save(store)
        return item

    def run(self, payload: MemoryInput) -> MemoryOutput:
        schema = MemoryOutput.model_json_schema()
        user_content = payload.model_dump_json()
        last_error = None
        for _ in range(2):
            result = self.llm.chat(
                messages=[{"role": "user", "content": user_content}],
                system=MEMORY_SYSTEM,
                temperature=0,
                max_tokens=1200,
                response_format={
                    "type": "json_schema",
                    "name": "memory_output",
                    "schema": schema,
                    "strict": False,
                },
                auto_route="memory",
            )
            parsed = result.get("parsed") or json.loads(result["text"])
            try:
                memory_output = MemoryOutput.model_validate(parsed)
                break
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
        else:
            raise last_error
        if memory_output.new_facts:
            self._persist_new_facts(payload, memory_output)
        return memory_output

    def _persist_new_facts(self, payload: MemoryInput, memory_output: MemoryOutput) -> None:
        store = self.load()
        existing_text = {fact.text.strip().casefold() for fact in store.facts}
        for candidate in memory_output.new_facts:
            normalized = candidate.text.strip()
            if not normalized or normalized.casefold() in existing_text:
                continue
            fact_id = hashlib.sha1(
                f"{normalized}|{payload.query}".encode("utf-8")
            ).hexdigest()[:12]
            fact = MemoryFact(
                id=fact_id,
                text=normalized,
                tags=candidate.tags,
                source_query=payload.query,
            )
            store.facts.append(fact)
            store.items.append(
                MemoryItem(
                    id=f"mem:{fact_id}",
                    kind="fact",
                    keywords=candidate.tags,
                    descriptor=normalized,
                    value={"text": normalized},
                    artifact_id=None,
                    source="memory",
                    run_id="durable",
                    confidence=1.0,
                )
            )
            memory_output.relevant_facts.append(fact)
            existing_text.add(normalized.casefold())
        self.save(store)

    def _short_descriptor(self, text: str) -> str:
        one_line = " ".join(text.split())
        if len(one_line) <= 140:
            return one_line
        return one_line[:137] + "..."

    def _keywords(self, text: str) -> list[str]:
        words = [
            word.strip(".,:;!?()[]{}\"'").casefold()
            for word in text.split()
            if len(word.strip(".,:;!?()[]{}\"'")) >= 4
        ]
        return sorted(set(words))[:8]
