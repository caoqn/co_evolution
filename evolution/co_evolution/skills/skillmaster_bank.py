from __future__ import annotations

from typing import Any

from co_evolution.schemas import Skill
from co_evolution.skills.failure_bank import FailurePatternBank
from co_evolution.skills.private_bank import PrivateSkillBank
from co_evolution.skills.shared_bank import SharedSkillBank


class SkillMasterBankView:
    """Export the prototype banks in SkillMaster's JSON skill-bank shape."""

    def __init__(
        self,
        private_bank: PrivateSkillBank,
        shared_bank: SharedSkillBank,
        failure_bank: FailurePatternBank,
    ) -> None:
        self.private_bank = private_bank
        self.shared_bank = shared_bank
        self.failure_bank = failure_bank

    def to_dict(self) -> dict[str, Any]:
        task_specific: dict[str, list[dict[str, str]]] = {}
        for skill in self.private_bank.all_skills():
            category = skill.owner_agent or "private"
            task_specific.setdefault(category, []).append(self._skill_to_skillmaster(skill))

        return {
            "general_skills": [
                self._skill_to_skillmaster(skill) for skill in self.shared_bank.list_all()
            ],
            "task_specific_skills": task_specific,
            "common_mistakes": [
                self._failure_to_skillmaster(pattern) for pattern in self.failure_bank.list_all()
            ],
        }

    def _skill_to_skillmaster(self, skill: Skill) -> dict[str, str]:
        return {
            "skill_id": skill.id,
            "title": skill.name,
            "principle": skill.procedure,
            "when_to_apply": ", ".join(skill.trigger),
        }

    def _failure_to_skillmaster(self, skill: Skill) -> dict[str, str]:
        return {
            "mistake_id": skill.id,
            "title": skill.name,
            "principle": skill.procedure,
            "when_to_avoid": ", ".join(skill.trigger),
        }
