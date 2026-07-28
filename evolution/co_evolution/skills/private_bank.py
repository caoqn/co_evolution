from __future__ import annotations

from collections import defaultdict

from co_evolution.schemas import Skill


class PrivateSkillBank:
    def __init__(self) -> None:
        self._skills: dict[str, list[Skill]] = defaultdict(list)

    def add(self, skill: Skill) -> None:
        if not skill.owner_agent:
            raise ValueError("private skills require owner_agent")
        skill.scope = "private"
        self._skills[skill.owner_agent].append(skill)

    def list_for_agent(self, agent_id: str) -> list[Skill]:
        return list(self._skills.get(agent_id, []))

    def all_skills(self) -> list[Skill]:
        return [skill for skills in self._skills.values() for skill in skills]

    def find(self, skill_id: str) -> Skill | None:
        for skill in self.all_skills():
            if skill.id == skill_id:
                return skill
        return None

    def clear(self) -> None:
        self._skills.clear()
