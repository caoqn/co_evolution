from __future__ import annotations

import re

from co_evolution.schemas import Agent, Skill, Subtask
from co_evolution.skills.private_bank import PrivateSkillBank
from co_evolution.skills.shared_bank import SharedSkillBank


class SkillRetriever:
    """Similarity-first skill retriever over active, evidence-backed skills."""

    def __init__(self, private_bank: PrivateSkillBank, shared_bank: SharedSkillBank) -> None:
        self.private_bank = private_bank
        self.shared_bank = shared_bank

    def select(self, agent: Agent, subtask: Subtask) -> Skill | None:
        candidates = self.candidates(agent, subtask, limit=1)
        return candidates[0] if candidates else None

    def candidates(self, agent: Agent, subtask: Subtask, limit: int = 3) -> list[Skill]:
        candidates = self.private_bank.list_for_agent(agent.id) + self.shared_bank.list_all()
        relevant = [skill for skill in candidates if self._is_relevant(skill, agent, subtask)]
        ranked = sorted(relevant, key=lambda skill: self._ranking_key(skill, agent, subtask), reverse=True)
        return ranked[:max(limit, 0)]

    def pending_candidates(self, agent: Agent, subtask: Subtask, limit: int = 3) -> list[Skill]:
        candidates = [
            skill
            for skill in self.private_bank.list_for_agent(agent.id)
            if skill.status == "pending"
            and skill.metadata.get("probe_ready") is True
            and self._matches_task(skill, agent, subtask)
        ]
        ranked = sorted(
            candidates,
            key=lambda skill: self._ranking_key(skill, agent, subtask),
            reverse=True,
        )
        return ranked[:max(limit, 0)]

    def score(self, skill: Skill, agent: Agent, subtask: Subtask) -> float:
        return self.similarity(skill, subtask)

    def similarity(self, skill: Skill, subtask: Subtask) -> float:
        required = {item.lower() for item in subtask.required_functions}
        trigger = {item.lower() for item in skill.trigger}
        trigger_overlap = len(required & trigger) / max(len(required), 1) if required else 0.0
        task_tokens = self._task_tokens(subtask)
        skill_tokens = self._skill_tokens(skill)
        token_overlap = len(task_tokens & skill_tokens) / max(len(task_tokens | skill_tokens), 1)
        return 0.6 * trigger_overlap + 0.4 * token_overlap

    def _ranking_key(self, skill: Skill, agent: Agent, subtask: Subtask) -> tuple[float, float, int]:
        owner_match = 1.0 if skill.owner_agent == agent.id else 0.0
        evidence_count = len(set(skill.success_cases))
        return (self.similarity(skill, subtask), owner_match, evidence_count)

    def _is_relevant(self, skill: Skill, agent: Agent, subtask: Subtask) -> bool:
        if not self._passes_status_filter(skill):
            return False
        return self._matches_task(skill, agent, subtask)

    def _matches_task(self, skill: Skill, agent: Agent, subtask: Subtask) -> bool:
        skill_role = str(skill.applicability.get("role", "")).strip()
        if skill_role and skill_role != agent.role:
            return False
        role_family = str(skill.applicability.get("role_family", "")).strip()
        if role_family and role_family != agent.role:
            return False
        applicable_agents = skill.applicability.get("applicable_agent_ids", [])
        if (
            isinstance(applicable_agents, list)
            and applicable_agents
            and agent.id not in applicable_agents
        ):
            return False
        required = {item.lower() for item in subtask.required_functions}
        trigger = {item.lower() for item in skill.trigger}
        # Ownership controls visibility and tie-breaking, not applicability. Without
        # this guard any active private skill could be injected into an unrelated
        # subtask handled by the same agent.
        # A planner-provided required function is the strongest applicability signal.
        # Lexical overlap is used only for legacy subtasks without that contract;
        # otherwise generic words such as "source" can cause unsafe reuse.
        if required:
            return bool(required & trigger)
        return self.similarity(skill, subtask) > 0.0

    def _passes_status_filter(self, skill: Skill) -> bool:
        lifecycle_status = str(skill.metadata.get("lifecycle_status", skill.status)).lower()
        if lifecycle_status in {"deprecated", "archived", "rejected", "disabled"}:
            return False
        return skill.status == "active"

    def _task_tokens(self, subtask: Subtask) -> set[str]:
        text = " ".join([subtask.description, subtask.required_role, " ".join(subtask.required_functions)])
        return self._tokens(text)

    def _skill_tokens(self, skill: Skill) -> set[str]:
        text = " ".join([skill.name, " ".join(skill.trigger), skill.procedure])
        return self._tokens(text)

    def _tokens(self, text: str) -> set[str]:
        return {token for token in re.findall(r"[a-zA-Z0-9_]+", text.lower()) if len(token) > 1}
