"""Proof-of-Perception JSON dump helper.

Writes per-call JSON for Perception and Decision layers under
state/pop/<run_id>/<layer>_<call>_iter<N>.json so graders can verify
typed contracts end-to-end.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


class PopDumper:
    def __init__(self, state_dir: str | Path = "state"):
        self.root = Path(state_dir) / "pop"
        self._counters: dict[str, int] = {}

    def dump(
        self,
        *,
        run_id: str | None,
        layer: str,
        call: str,
        iteration: int,
        system: str,
        user_content: str,
        raw_response: Any,
        parsed: Any,
    ) -> None:
        if not run_id:
            return
        run_dir = self.root / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        key = f"{layer}_{call}_iter{iteration}"
        seq = self._counters.get(key, 0)
        self._counters[key] = seq + 1
        suffix = "" if seq == 0 else f"_{seq}"
        path = run_dir / f"{key}{suffix}.json"
        payload = {
            "layer": layer,
            "call": call,
            "iteration": iteration,
            "prompt": {"system": system, "user": _maybe_json(user_content)},
            "raw_response": raw_response,
            "parsed": parsed,
        }
        path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")


def _maybe_json(text: str) -> Any:
    try:
        return json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return text
