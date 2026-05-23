"""Session 6 agent loop.

Usage:
    uv run python agent6.py "your query"
    uv run python agent6.py --reset "remember that my project codename is Atlas"
"""

from __future__ import annotations

import argparse
import asyncio
import shutil
import uuid
from pathlib import Path

from action import ActionLayer
from artifacts import ArtifactsLayer
from decision import DecisionLayer
from memory import MemoryLayer
from perception import PerceptionLayer
from pop_dump import PopDumper
from schemas import (
    ActionInput,
    ActionHistoryItem,
    ActionOutput,
    AgentResult,
    AnswerHistoryItem,
    DecisionInput,
    Goal,
    HistoryItem,
    MemoryInput,
    PerceptionInput,
    PerceptionObserveInput,
)


class Agent6:
    def __init__(
        self,
        *,
        state_dir: str | Path = "state",
        max_iterations: int = 8,
        mcp_server_path: str | Path = "mcp_server.py",
    ):
        self.max_iterations = max_iterations
        self.pop = PopDumper(state_dir=state_dir)
        self.perception = PerceptionLayer(pop=self.pop)
        self.memory = MemoryLayer(state_dir=state_dir)
        self.artifacts = ArtifactsLayer(state_dir=state_dir)
        self.decision = DecisionLayer(pop=self.pop)
        self.action = ActionLayer(server_path=mcp_server_path)

    async def run(self, query: str) -> AgentResult:
        run_id = uuid.uuid4().hex[:12]
        perception = self.perception.run(PerceptionInput(query=query), run_id=run_id, iteration=1)
        self.memory.remember(
            query,
            perception=perception,
            source="user_query",
            run_id=run_id,
        )

        history: list[HistoryItem] = []
        actions: list[ActionOutput] = []
        prior_goals: list[Goal] = []
        latest_memory = None

        async with self.action.open() as action_session:
            tools = await action_session.list_tools()

            for iteration in range(1, self.max_iterations + 1):
                latest_memory = self.memory.read(
                    query,
                    perception=perception,
                    action_history=actions,
                    history=history,
                    iteration=iteration,
                )
                observation = self.perception.observe(
                    PerceptionObserveInput(
                        query=query,
                        memory=latest_memory,
                        history=history,
                        prior_goals=prior_goals,
                        run_id=run_id,
                    ),
                    run_id=run_id,
                    iteration=iteration,
                )
                prior_goals = observation.goals
                if observation.all_done:
                    break

                goal = (
                    observation.next_unfinished()
                    if observation.goals
                    else Goal(id="goal:main", text=perception.expected_output)
                )
                attached = []
                attach_artifact_id = goal.attach_artifact_id or self._latest_artifact_id(history)
                if self.artifacts.exists(attach_artifact_id):
                    assert attach_artifact_id is not None
                    attached.append(
                        self.artifacts.get_attachment(
                            attach_artifact_id,
                            query=f"{query}\n{goal.text}",
                        )
                    )

                decision = self.decision.run(
                    DecisionInput(
                        query=query,
                        perception=perception,
                        memory=latest_memory,
                        action_history=actions,
                        history=history,
                        goal=goal,
                        attached_artifacts=attached,
                        available_tools=tools,
                        iteration=iteration,
                        max_iterations=self.max_iterations,
                    ),
                    run_id=run_id,
                )
                if decision.next_action == "final":
                    history.append(
                        AnswerHistoryItem(
                            iteration=iteration,
                            goal_id=goal.id,
                            text=decision.final_answer or "",
                        )
                    )
                    return AgentResult(
                        query=query,
                        final_answer=decision.final_answer or "",
                        iterations=iteration,
                        perception=perception,
                        relevant_memory=latest_memory.relevant_facts,
                        actions=actions,
                        history=history,
                    )

                assert decision.tool_request is not None
                action_output = await action_session.run(
                    ActionInput(iteration=iteration, request=decision.tool_request)
                )
                action_output = self.artifacts.attach_if_needed(action_output)
                self.memory.record_outcome(
                    query=query,
                    action_output=action_output,
                    run_id=run_id,
                    goal_id=goal.id,
                )
                actions.append(action_output)
                history.append(
                    ActionHistoryItem(
                        iteration=iteration,
                        goal_id=goal.id,
                        tool_request=decision.tool_request,
                        result_descriptor=action_output.descriptor or action_output.observation[:300],
                        artifact_id=action_output.artifact_id,
                    )
                )

            store = self.memory.load()
            latest_memory = latest_memory or self.memory.run(
                MemoryInput(
                    query=query,
                    perception=perception,
                    stored_facts=store.facts,
                    stored_items=store.items,
                    action_history=actions,
                    history=history,
                    iteration=self.max_iterations,
                )
            )
            fallback = self.decision.run(
                DecisionInput(
                    query=(
                        query
                        + "\n\nYou have reached the iteration limit. Return the best final "
                        "answer supported by the memory and observations."
                    ),
                    perception=perception,
                    memory=latest_memory,
                    action_history=actions,
                    history=history,
                    goal=prior_goals[0] if prior_goals else None,
                    available_tools=tools,
                    iteration=self.max_iterations,
                    max_iterations=self.max_iterations,
                ),
                run_id=run_id,
            )
            return AgentResult(
                query=query,
                final_answer=fallback.final_answer or "I could not complete the query within the iteration limit.",
                iterations=self.max_iterations,
                perception=perception,
                relevant_memory=latest_memory.relevant_facts,
                actions=actions,
                history=history,
            )

    def _latest_artifact_id(self, history: list[HistoryItem]) -> str | None:
        for item in reversed(history):
            if isinstance(item, ActionHistoryItem) and item.artifact_id:
                return item.artifact_id
        return None


def _clean_state(state_dir: Path) -> None:
    if state_dir.exists():
        shutil.rmtree(state_dir)
    state_dir.mkdir(parents=True, exist_ok=True)


async def _main() -> None:
    parser = argparse.ArgumentParser(description="Run the Session 6 agent.")
    parser.add_argument("query", nargs="+", help="Query to run.")
    parser.add_argument("--state-dir", default="state", help="Durable memory directory.")
    parser.add_argument("--max-iterations", type=int, default=8, help="Maximum agent loop iterations.")
    parser.add_argument("--reset", action="store_true", help="Clear state/ before running this query.")
    parser.add_argument("--trace", action="store_true", help="Print action observations after the final answer.")
    args = parser.parse_args()

    state_dir = Path(args.state_dir)
    if args.reset:
        _clean_state(state_dir)

    query = " ".join(args.query)
    agent = Agent6(state_dir=state_dir, max_iterations=args.max_iterations)
    result = await agent.run(query)

    print(f"Final answer: {result.final_answer}")
    print(f"Iterations: {result.iterations}")
    if result.relevant_memory:
        print("Relevant memory:")
        for fact in result.relevant_memory:
            print(f"- {fact.text}")
    if args.trace and result.actions:
        print("Trace:")
        for action in result.actions:
            print(f"- Iteration {action.iteration}: {action.request.name}")
            print(action.observation)


if __name__ == "__main__":
    asyncio.run(_main())
