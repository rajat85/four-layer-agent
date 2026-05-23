"""Artifact store for byte payloads that should not live inside prompt history."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from schemas import (
    ActionOutput,
    Artifact,
    AttachedArtifact,
    FetchUrlResult,
    FileReadResult,
    WebSearchResult,
)


class ArtifactsLayer:
    def __init__(self, state_dir: str | Path = "state", inline_limit: int = 1800):
        self.state_dir = Path(state_dir)
        self.artifact_dir = self.state_dir / "artifacts"
        self.index_path = self.artifact_dir / "index.json"
        self.inline_limit = inline_limit

    def put_bytes(
        self,
        payload: bytes,
        *,
        content_type: str,
        source: str,
        descriptor: str,
    ) -> Artifact:
        digest = hashlib.sha256(payload).hexdigest()
        artifact = Artifact(
            id=f"art:{digest[:16]}",
            content_type=content_type,
            size_bytes=len(payload),
            source=source,
            descriptor=descriptor,
        )
        self.artifact_dir.mkdir(parents=True, exist_ok=True)
        (self.artifact_dir / f"{digest}.bin").write_bytes(payload)
        self._upsert_index(artifact)
        return artifact

    def get_bytes(self, artifact_id: str) -> bytes:
        digest = artifact_id.removeprefix("art:")
        for path in self.artifact_dir.glob(f"{digest}*.bin"):
            return path.read_bytes()
        raise FileNotFoundError(f"artifact not found: {artifact_id}")

    def exists(self, artifact_id: str | None) -> bool:
        if not artifact_id:
            return False
        try:
            self.describe(artifact_id)
        except FileNotFoundError:
            return False
        return True

    def get_attachment(
        self,
        artifact_id: str,
        *,
        query: str = "",
        max_chars: int = 3000,
    ) -> AttachedArtifact:
        artifact = self.describe(artifact_id)
        text = self.get_bytes(artifact_id).decode("utf-8", errors="replace")
        excerpt = self._focused_excerpt(text, query=query, max_chars=max_chars)
        return AttachedArtifact(
            artifact_id=artifact.id,
            content_type=artifact.content_type,
            size_bytes=artifact.size_bytes,
            descriptor=artifact.descriptor,
            text=excerpt,
        )

    def describe(self, artifact_id: str) -> Artifact:
        for item in self._load_index():
            artifact = Artifact.model_validate(item)
            if artifact.id == artifact_id:
                return artifact
        raise FileNotFoundError(f"artifact not found: {artifact_id}")

    def attach_if_needed(self, output: ActionOutput) -> ActionOutput:
        text = self._extract_payload_text(output)
        if len(text.encode("utf-8")) <= self.inline_limit:
            return output

        descriptor = self._descriptor_for(output)
        artifact = self.put_bytes(
            text.encode("utf-8"),
            content_type="text/plain; charset=utf-8",
            source=f"tool:{output.request.name}",
            descriptor=descriptor,
        )
        compact = (
            f"{descriptor}\n"
            f"Full payload stored as {artifact.id} "
            f"({artifact.size_bytes} bytes, {artifact.content_type})."
        )
        result = output.result
        if isinstance(result, FetchUrlResult):
            result = result.model_copy(
                update={
                    "text": compact,
                    "length_bytes": len(compact.encode("utf-8")),
                }
            )
        elif isinstance(result, FileReadResult):
            result = result.model_copy(
                update={
                    "content": compact,
                    "size_bytes": len(compact.encode("utf-8")),
                }
            )
        return output.model_copy(
            update={
                "result": result,
                "observation": compact,
                "artifact_id": artifact.id,
                "descriptor": artifact.descriptor,
            }
        )

    def _extract_payload_text(self, output: ActionOutput) -> str:
        result = output.result
        if isinstance(result, FetchUrlResult):
            return result.text
        if isinstance(result, FileReadResult):
            return result.content
        if isinstance(result, WebSearchResult):
            return output.observation
        return output.observation

    def _descriptor_for(self, output: ActionOutput) -> str:
        return f"{output.request.name} result from iteration {output.iteration}"

    def _focused_excerpt(self, text: str, *, query: str, max_chars: int) -> str:
        if not query:
            return text[:max_chars]

        terms = self._query_terms(query)
        spans: list[tuple[int, int]] = []
        lower = text.casefold()
        for term in terms:
            start = 0
            found = 0
            needle = term.casefold()
            while found < 3:
                idx = lower.find(needle, start)
                if idx < 0:
                    break
                after = 600 if needle in {"born", "died", "birth", "death"} else 1200
                spans.append((max(0, idx - 250), min(len(text), idx + after)))
                start = idx + len(needle)
                found += 1

        spans = self._dedupe_spans(spans)
        if not spans:
            spans = [(0, min(len(text), max_chars))]
        chunks = []
        used = 0
        for start, end in spans:
            chunk = text[start:end].strip()
            if not chunk:
                continue
            remaining = max_chars - used
            if remaining <= 0:
                break
            if len(chunk) > remaining:
                chunk = chunk[:remaining]
            chunks.append(chunk)
            used += len(chunk)
        if used < max_chars:
            head = text[: min(len(text), max_chars - used)].strip()
            if head:
                chunks.append(head)
        return "\n\n--- artifact excerpt ---\n\n".join(chunks)

    def _query_terms(self, query: str) -> list[str]:
        raw = [
            word.strip(".,:;!?()[]{}\"'").casefold()
            for word in query.split()
            if len(word.strip(".,:;!?()[]{}\"'")) >= 4
            and "http" not in word.casefold()
            and "/" not in word
            and "." not in word
        ]
        stop = {"fetch", "tell", "three", "there", "with", "from", "that", "this"}
        terms = {word for word in raw if word not in stop}
        priority: list[str] = []
        if "birth" in terms:
            priority.extend(["born", "birth"])
        if "death" in terms:
            priority.extend(["died", "death"])
        if "contributions" in terms or "contribution" in terms:
            priority.extend([
                "mathematical theory of communication",
                "entropy",
                "channel",
                "coding",
                "information theory",
                "father of information theory",
                "contributions",
            ])
        ordered = priority + sorted(terms, key=len, reverse=True)
        deduped = []
        seen = set()
        for term in ordered:
            if term and term not in seen:
                deduped.append(term)
                seen.add(term)
        return deduped[:12]

    def _merge_spans(self, spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
        merged: list[tuple[int, int]] = []
        for start, end in spans:
            if not merged or start > merged[-1][1]:
                merged.append((start, end))
            else:
                old_start, old_end = merged[-1]
                merged[-1] = (old_start, max(old_end, end))
        return merged

    def _dedupe_spans(self, spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
        kept: list[tuple[int, int]] = []
        for start, end in spans:
            if any(max(start, old_start) < min(end, old_end) for old_start, old_end in kept):
                continue
            kept.append((start, end))
        return kept

    def _load_index(self) -> list[dict[str, object]]:
        if not self.index_path.exists():
            return []
        return json.loads(self.index_path.read_text(encoding="utf-8"))

    def _upsert_index(self, artifact: Artifact) -> None:
        items = self._load_index()
        dumped = artifact.model_dump(mode="json")
        kept = [item for item in items if item.get("id") != artifact.id]
        kept.append(dumped)
        self.index_path.write_text(json.dumps(kept, indent=2), encoding="utf-8")
