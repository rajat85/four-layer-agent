"""Typed contracts for the Session 6 agent.

Every boundary between cognitive layers uses these Pydantic v2 models. Tool
arguments and observations are explicit typed models as well, so the agent does
not pass free-form dictionaries between roles.
"""

from __future__ import annotations

from datetime import datetime
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, PositiveInt, model_validator


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SearchResultItem(StrictModel):
    title: str = ""
    url: str = ""
    snippet: str = ""


class WebSearchArgs(StrictModel):
    query: str
    max_results: int = Field(default=5, ge=1, le=5)


class FetchUrlArgs(StrictModel):
    url: str
    timeout: int = Field(default=20, ge=1, le=60)


class GetTimeArgs(StrictModel):
    timezone: str = "UTC"


class CurrencyConvertArgs(StrictModel):
    amount: float
    from_currency: str = Field(min_length=3, max_length=3)
    to_currency: str = Field(min_length=3, max_length=3)


class ReadFileArgs(StrictModel):
    path: str


class ListDirArgs(StrictModel):
    path: str = "."


class CreateFileArgs(StrictModel):
    path: str
    content: str


class UpdateFileArgs(StrictModel):
    path: str
    content: str


class EditFileArgs(StrictModel):
    path: str
    find: str
    replace: str
    replace_all: bool = False


ToolName = Literal[
    "web_search",
    "fetch_url",
    "get_time",
    "currency_convert",
    "read_file",
    "list_dir",
    "create_file",
    "update_file",
    "edit_file",
]


class ToolRequest(StrictModel):
    """A typed single-tool request.

    The field matching ``name`` must be populated. This shape keeps tool
    arguments typed without asking the LLM to emit provider-specific tool calls.
    """

    name: ToolName
    web_search: WebSearchArgs | None = None
    fetch_url: FetchUrlArgs | None = None
    get_time: GetTimeArgs | None = None
    currency_convert: CurrencyConvertArgs | None = None
    read_file: ReadFileArgs | None = None
    list_dir: ListDirArgs | None = None
    create_file: CreateFileArgs | None = None
    update_file: UpdateFileArgs | None = None
    edit_file: EditFileArgs | None = None

    @model_validator(mode="after")
    def matching_arguments(self) -> "ToolRequest":
        supplied = [field for field in ToolName.__args__ if getattr(self, field) is not None]
        if supplied != [self.name]:
            raise ValueError(
                "exactly the argument field matching name must be supplied; "
                f"name={self.name!r}, supplied={supplied!r}"
            )
        return self

    def mcp_arguments(self) -> dict[str, object]:
        args = getattr(self, self.name)
        if args is None:
            raise ValueError(f"missing typed arguments for {self.name}")
        return args.model_dump()


class ToolSpec(StrictModel):
    name: ToolName
    description: str = ""


class WebSearchResult(StrictModel):
    kind: Literal["web_search"] = "web_search"
    results: list[SearchResultItem] = Field(default_factory=list)


class FetchUrlResult(StrictModel):
    kind: Literal["fetch_url"] = "fetch_url"
    status: int
    content_type: str = ""
    length_bytes: int = 0
    text: str = ""


class TimeResult(StrictModel):
    kind: Literal["get_time"] = "get_time"
    iso: str
    human: str
    timezone: str
    offset_hours: float


class CurrencyResult(StrictModel):
    kind: Literal["currency_convert"] = "currency_convert"
    amount: float
    from_currency: str = Field(alias="from")
    to_currency: str = Field(alias="to")
    rate: float
    converted: float
    date: str
    source: str

    model_config = ConfigDict(extra="forbid", populate_by_name=True)


class FileReadResult(StrictModel):
    kind: Literal["read_file"] = "read_file"
    path: str
    size_bytes: int
    content: str
    encoding: str = "utf-8"


class DirEntry(StrictModel):
    name: str
    type: Literal["dir", "file"]
    size_bytes: int


class ListDirResult(StrictModel):
    kind: Literal["list_dir"] = "list_dir"
    entries: list[DirEntry] = Field(default_factory=list)


class FileWriteResult(StrictModel):
    kind: Literal["create_file", "update_file"]
    ok: bool
    path: str
    size_bytes: int


class FileEditResult(StrictModel):
    kind: Literal["edit_file"] = "edit_file"
    ok: bool
    path: str
    replacements: int
    size_bytes: int


class ToolErrorResult(StrictModel):
    kind: Literal["tool_error"] = "tool_error"
    tool_name: ToolName
    message: str


ActionResult = Annotated[
    WebSearchResult
    | FetchUrlResult
    | TimeResult
    | CurrencyResult
    | FileReadResult
    | ListDirResult
    | FileWriteResult
    | FileEditResult
    | ToolErrorResult,
    Field(discriminator="kind"),
]


class ActionInput(StrictModel):
    iteration: PositiveInt
    request: ToolRequest


class ActionOutput(StrictModel):
    iteration: PositiveInt
    request: ToolRequest
    result: ActionResult
    observation: str
    artifact_id: str | None = None
    descriptor: str | None = None


class MemoryFact(StrictModel):
    id: str
    text: str
    tags: list[str] = Field(default_factory=list)
    source_query: str = ""
    created_at: str = Field(default_factory=lambda: datetime.utcnow().isoformat(timespec="seconds") + "Z")


class MemoryItem(StrictModel):
    """Durable memory record: facts, preferences, tool outcomes, scratchpad."""

    id: str
    kind: Literal["fact", "preference", "tool_outcome", "scratchpad"]
    keywords: list[str] = Field(default_factory=list)
    descriptor: str
    value: dict[str, Any] = Field(default_factory=dict)
    artifact_id: str | None = None
    source: str
    run_id: str
    goal_id: str | None = None
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    created_at: datetime = Field(default_factory=datetime.utcnow)


class Artifact(StrictModel):
    id: str
    content_type: str
    size_bytes: int
    source: str
    descriptor: str


class Goal(StrictModel):
    id: str
    text: str
    done: bool = False
    attach_artifact_id: str | None = None


class Observation(StrictModel):
    goals: list[Goal] = Field(default_factory=list)

    @property
    def all_done(self) -> bool:
        return bool(self.goals) and all(goal.done for goal in self.goals)

    def next_unfinished(self) -> Goal:
        for goal in self.goals:
            if not goal.done:
                return goal
        raise ValueError("no unfinished goals")


class AttachedArtifact(StrictModel):
    artifact_id: str
    content_type: str
    size_bytes: int
    descriptor: str
    text: str


class AnswerHistoryItem(StrictModel):
    kind: Literal["answer"] = "answer"
    iteration: int
    goal_id: str | None = None
    text: str


class ActionHistoryItem(StrictModel):
    kind: Literal["action"] = "action"
    iteration: int
    goal_id: str | None = None
    tool_request: ToolRequest
    result_descriptor: str
    artifact_id: str | None = None


HistoryItem = Annotated[AnswerHistoryItem | ActionHistoryItem, Field(discriminator="kind")]


class MemoryWriteCandidate(StrictModel):
    text: str
    tags: list[str] = Field(default_factory=list)
    importance: Literal["low", "medium", "high"] = "medium"


class MemoryStore(StrictModel):
    facts: list[MemoryFact] = Field(default_factory=list)
    items: list[MemoryItem] = Field(default_factory=list)


class PerceptionInput(StrictModel):
    query: str


class PerceptionOutput(StrictModel):
    normalized_query: str
    intent: Literal[
        "answer_question",
        "research",
        "time_lookup",
        "currency_lookup",
        "file_operation",
        "store_memory",
        "recall_memory",
        "mixed",
    ]
    entities: list[str] = Field(default_factory=list)
    constraints: list[str] = Field(default_factory=list)
    expected_output: str = "concise final answer"
    needs_tools: bool = True
    needs_durable_memory: bool = False


class MemoryInput(StrictModel):
    query: str
    perception: PerceptionOutput
    stored_facts: list[MemoryFact] = Field(default_factory=list)
    stored_items: list[MemoryItem] = Field(default_factory=list)
    action_history: list[ActionOutput] = Field(default_factory=list)
    history: list[HistoryItem] = Field(default_factory=list)
    iteration: int = Field(default=1, ge=1)


class MemoryOutput(StrictModel):
    relevant_facts: list[MemoryFact] = Field(default_factory=list)
    relevant_items: list[MemoryItem] = Field(default_factory=list)
    new_facts: list[MemoryWriteCandidate] = Field(default_factory=list)
    memory_summary: str = ""
    answerable_from_memory: bool = False


class DecisionInput(StrictModel):
    query: str
    perception: PerceptionOutput
    memory: MemoryOutput
    action_history: list[ActionOutput] = Field(default_factory=list)
    history: list[HistoryItem] = Field(default_factory=list)
    goal: Goal | None = None
    attached_artifacts: list[AttachedArtifact] = Field(default_factory=list)
    available_tools: list[ToolSpec] = Field(default_factory=list)
    iteration: PositiveInt = 1
    max_iterations: PositiveInt = 8


class DecisionOutput(StrictModel):
    next_action: Literal["tool", "final"]
    rationale: str
    tool_request: ToolRequest | None = None
    final_answer: str | None = None
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def valid_choice(self) -> "DecisionOutput":
        if self.next_action == "tool" and self.tool_request is None:
            raise ValueError("tool_request is required when next_action is tool")
        if self.next_action == "final" and not self.final_answer:
            raise ValueError("final_answer is required when next_action is final")
        return self


class AgentResult(StrictModel):
    query: str
    final_answer: str
    iterations: int
    perception: PerceptionOutput
    relevant_memory: list[MemoryFact] = Field(default_factory=list)
    actions: list[ActionOutput] = Field(default_factory=list)
    history: list[HistoryItem] = Field(default_factory=list)


class PerceptionObserveInput(StrictModel):
    query: str
    memory: MemoryOutput
    history: list[HistoryItem] = Field(default_factory=list)
    prior_goals: list[Goal] = Field(default_factory=list)
    run_id: str
