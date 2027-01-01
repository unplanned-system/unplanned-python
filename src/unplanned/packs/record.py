"""Writing episodes as training data, in the format ``unplanned.turns/1`` that exports also use."""

from __future__ import annotations

import json
import os
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from ..env import Finish, Tool
from .package import Package
from .reward import total


@dataclass(frozen=True)
class Producer:
    """Who chose the actions. Mind the terms of the model's provider before training on its output."""

    name: str
    kind: str = "model"  # model | human | script
    agent: str = ""
    version: str = ""


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds").replace("+00:00", "Z")


class Recorder:
    """Appends every finished episode to a JSONL file. Nothing is scrubbed: outputs of the machines are
    written as they came, with the made-up addresses and passwords of the task in them."""

    def __init__(self, path: str | os.PathLike[str], producer: Producer) -> None:
        if producer.kind not in ("model", "human", "script"):
            raise ValueError("a producer's kind is model, human or script")
        self.path, self.producer = os.fspath(path), producer
        self._lock = threading.Lock()

    def write(self, pack: Package, episode: str, first: str, turns: list[dict[str, Any]], *, passed: bool, ended_by: str, failure: str,
              seconds: float, missing: list[str], simulated: bool, variation: dict[str, Any] | None = None) -> None:
        shown = first
        lines: list[dict[str, Any]] = []
        for n, t in enumerate(turns, 1):
            last = n == len(turns)
            action = t["action"]
            if isinstance(action, Tool):
                call = {"tool": action.name, "arguments": dict(action.arguments)}
            elif isinstance(action, Finish) or action.strip() == "finish":
                call = {"tool": "finish", "arguments": {"note": action.note if isinstance(action, Finish) else ""}}
            else:
                call = {"tool": "run_command", "arguments": {"command": action}}
            lines.append({"kind": "turn", "trajectory": episode, "turn": n, "at": t["at"], "observation": shown, "action": call,
                          "result": {"text": t["obs"], "seconds": round(t["took"], 6)}, "reward": total(t["parts"]), "reward_parts": t["parts"],
                          "terminated": last and ended_by == "done", "truncated": last and ended_by != "done"})
            shown = t["obs"]
        p = self.producer
        meta = {"kind": "meta", "format": "unplanned.turns/1", "trajectory": episode, "canary": pack.canary, "task": pack.task, "package": pack.id,
                "mode": "shell", "statement": first, "producer": {k: v for k, v in vars(p).items() if v}, "outcome": "passed" if passed else "failed",
                "ended_by": ended_by, "turns": len(lines), "seconds": seconds, "return": sum(x["reward"] for x in lines), "simulated": simulated,
                "scrubbed": False, "variation": variation or {"canonical": True}, "recorded_by": "training_episode"}
        if not passed:
            meta["failure"] = failure
        if missing:
            meta["terms_not_measured"] = missing
        text = "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in [meta, *lines])
        with self._lock, open(self.path, "a", encoding="utf-8") as f:
            f.write(text)
