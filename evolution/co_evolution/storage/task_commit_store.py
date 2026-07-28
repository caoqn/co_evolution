from __future__ import annotations

import json
import os
from pathlib import Path
import re
from typing import Any
from uuid import uuid4


class TaskCommitStore:
    """Atomic per-task result records used as the source of resume truth."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def commit(self, split: str, task_id: str, row: dict[str, Any]) -> None:
        path = self._path(split, task_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(f".{path.name}.tmp-{uuid4().hex[:8]}")
        try:
            with temporary.open("w", encoding="utf-8") as file:
                json.dump(row, file, ensure_ascii=False, indent=2)
                file.flush()
                os.fsync(file.fileno())
            os.replace(temporary, path)
            self._fsync_directory(path.parent)
        finally:
            if temporary.exists():
                temporary.unlink()

    def load(self, split: str, task_id: str) -> dict[str, Any] | None:
        path = self._path(split, task_id)
        if not path.exists():
            return None
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return None
        return payload if isinstance(payload, dict) else None

    def committed_task_ids(self, split: str) -> set[str]:
        directory = self.root / self._slug(split)
        if not directory.exists():
            return set()
        task_ids: set[str] = set()
        for path in directory.glob("*.json"):
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                continue
            if isinstance(payload, dict) and payload.get("task_id"):
                task_ids.add(str(payload["task_id"]))
        return task_ids

    def _path(self, split: str, task_id: str) -> Path:
        digest = self._slug(task_id)
        return self.root / self._slug(split) / f"{digest}.json"

    def _slug(self, value: str) -> str:
        return re.sub(r"[^a-zA-Z0-9_.-]+", "_", value).strip("_") or "unknown"

    def _fsync_directory(self, path: Path) -> None:
        descriptor = os.open(path, os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
