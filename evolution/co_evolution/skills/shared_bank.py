from __future__ import annotations

from co_evolution.schemas import Skill


class SharedSkillBank:
    def __init__(self, seed_skills: list[Skill] | None = None) -> None:
        self._skills: list[Skill] = []
        for skill in seed_skills or []:
            self.add(skill)

    def add(self, skill: Skill) -> None:
        skill.scope = "shared"
        skill.owner_agent = None
        self._skills.append(skill)

    def list_all(self) -> list[Skill]:
        return list(self._skills)

    def find(self, skill_id: str) -> Skill | None:
        return next((skill for skill in self._skills if skill.id == skill_id), None)

    def has(self, skill_id: str) -> bool:
        return self.find(skill_id) is not None

    def clear(self) -> None:
        self._skills.clear()
