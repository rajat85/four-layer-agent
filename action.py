"""Action layer: execute typed tool requests through the MCP stdio server."""

from __future__ import annotations

import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from schemas import (
    ActionInput,
    ActionOutput,
    CurrencyResult,
    DirEntry,
    FetchUrlResult,
    FileEditResult,
    FileReadResult,
    FileWriteResult,
    ListDirResult,
    SearchResultItem,
    TimeResult,
    ToolErrorResult,
    ToolName,
    ToolRequest,
    ToolSpec,
    WebSearchResult,
)


class ActionLayer:
    def __init__(self, server_path: str | Path = "mcp_server.py"):
        self.server_path = Path(server_path).resolve()
        self._server = StdioServerParameters(
            command="uv",
            args=["run", "python", str(self.server_path)],
            cwd=str(self.server_path.parent),
        )

    @asynccontextmanager
    async def open(self):
        async with stdio_client(self._server) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                yield ActionSession(self, session)

    async def list_tools(self) -> list[ToolSpec]:
        async with self.open() as session:
            return await session.list_tools()

    async def run(self, payload: ActionInput) -> ActionOutput:
        async with self.open() as session:
            return await session.run(payload)

    async def _list_tools_with_session(self, session: ClientSession) -> list[ToolSpec]:
        response = await session.list_tools()
        specs: list[ToolSpec] = []
        for tool in response.tools:
            try:
                specs.append(ToolSpec(name=tool.name, description=tool.description or ""))
            except Exception:
                continue
        return specs

    async def _run_with_session(self, session: ClientSession, payload: ActionInput) -> ActionOutput:
        try:
            response = await session.call_tool(payload.request.name, payload.request.mcp_arguments())
            data = self._extract_data(response)
            result = self._typed_result(payload.request.name, data)
        except Exception as exc:
            result = ToolErrorResult(tool_name=payload.request.name, message=str(exc))
        return ActionOutput(
            iteration=payload.iteration,
            request=payload.request,
            result=result,
            observation=self._summarize_result(result),
        )

    def _extract_data(self, response: Any) -> Any:
        structured = getattr(response, "structuredContent", None)
        if structured is not None:
            return structured
        structured = getattr(response, "structured_content", None)
        if structured is not None:
            return structured
        content = getattr(response, "content", None) or []
        if not content:
            return {}
        if len(content) == 1 and hasattr(content[0], "text"):
            text = content[0].text
            try:
                return json.loads(text)
            except json.JSONDecodeError:
                return {"text": text}
        texts = [item.text for item in content if hasattr(item, "text")]
        return {"text": "\n".join(texts)}

    def _typed_result(self, name: ToolName, data: Any):
        if isinstance(data, dict) and set(data) == {"result"}:
            data = data["result"]
        if name == "web_search":
            items = [SearchResultItem.model_validate(item) for item in data]
            return WebSearchResult(results=items)
        if name == "fetch_url":
            return FetchUrlResult.model_validate({"kind": "fetch_url", **data})
        if name == "get_time":
            return TimeResult.model_validate({"kind": "get_time", **data})
        if name == "currency_convert":
            return CurrencyResult.model_validate({"kind": "currency_convert", **data})
        if name == "read_file":
            return FileReadResult.model_validate({"kind": "read_file", **data})
        if name == "list_dir":
            entries = [DirEntry.model_validate(item) for item in data]
            return ListDirResult(entries=entries)
        if name in ("create_file", "update_file"):
            return FileWriteResult.model_validate({"kind": name, **data})
        if name == "edit_file":
            return FileEditResult.model_validate({"kind": "edit_file", **data})
        raise ValueError(f"unsupported tool: {name}")

    def _summarize_result(self, result) -> str:
        if isinstance(result, WebSearchResult):
            if not result.results:
                return "web_search returned no results."
            lines = [
                f"{idx + 1}. {item.title} | {item.url} | {item.snippet}"
                for idx, item in enumerate(result.results)
            ]
            return "web_search results:\n" + "\n".join(lines)
        if isinstance(result, FetchUrlResult):
            text = result.text[:4000]
            return f"fetch_url status={result.status}, length={result.length_bytes}\n{text}"
        if isinstance(result, TimeResult):
            return f"get_time returned {result.human} ({result.iso})."
        if isinstance(result, CurrencyResult):
            return (
                f"currency_convert returned {result.amount} {result.from_currency} = "
                f"{result.converted} {result.to_currency} at rate {result.rate} "
                f"on {result.date} from {result.source}."
            )
        if isinstance(result, FileReadResult):
            return f"read_file {result.path} ({result.size_bytes} bytes):\n{result.content}"
        if isinstance(result, ListDirResult):
            entries = ", ".join(f"{e.name} ({e.type}, {e.size_bytes} bytes)" for e in result.entries)
            return f"list_dir returned: {entries}"
        if isinstance(result, FileWriteResult):
            return f"{result.kind} succeeded for {result.path} ({result.size_bytes} bytes)."
        if isinstance(result, FileEditResult):
            return (
                f"edit_file succeeded for {result.path}: "
                f"{result.replacements} replacement(s), {result.size_bytes} bytes."
            )
        if isinstance(result, ToolErrorResult):
            return f"{result.tool_name} failed: {result.message}"
        return str(result)


class ActionSession:
    def __init__(self, layer: ActionLayer, session: ClientSession):
        self._layer = layer
        self._session = session

    async def list_tools(self) -> list[ToolSpec]:
        return await self._layer._list_tools_with_session(self._session)

    async def run(self, payload: ActionInput) -> ActionOutput:
        return await self._layer._run_with_session(self._session, payload)
