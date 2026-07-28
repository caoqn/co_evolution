from __future__ import annotations

from co_evolution.schemas import Skill


class FailurePatternBank:
    def __init__(self) -> None:
        self._patterns: list[Skill] = []

    def add(self, pattern: Skill) -> None:
        pattern.scope = "failure_pattern"
        self._patterns.append(pattern)

    def list_all(self) -> list[Skill]:
        return list(self._patterns)

    def clear(self) -> None:
        self._patterns.clear()
