from __future__ import annotations

import re
from copy import deepcopy

from co_evolution.schemas import Evaluation, ProcedureStep, Skill, SkillEditProposal, Trajectory, normalize_procedure_steps, procedure_text


class SkillContentEditor:
    """Apply the validated skill patch without granting an LLM write access."""

    def __init__(self, llm_client: object | None = None) -> None:
        # Kept for constructor compatibility. LLMs propose patches upstream only.
        self.llm_client = llm_client

    def rewrite(
        self,
        skill: Skill,
        edit: SkillEditProposal,
        trajectory: Trajectory,
        evaluation: Evaluation,
    ) -> Skill:
        return self._fallback_rewrite(skill, edit)

    def _fallback_rewrite(self, skill: Skill, edit: SkillEditProposal) -> Skill:
        revised = deepcopy(skill)
        patch = edit.proposed_patch
        set_values = patch.get("legacy_set", {}) if isinstance(patch.get("legacy_set", {}), dict) else {}
        additions = patch.get("add", {}) if isinstance(patch.get("add", {}), dict) else {}

        name = str(set_values.get("name") or skill.name).strip()
        if name:
            revised.name = name
        revised.trigger = self._merge_lists(skill.trigger, additions.get("trigger"))
        revised.procedure_steps = self._merge_steps(self._steps(skill), additions.get("procedure_steps"))
        revised.failure_guards = self._merge_lists(skill.failure_guards, additions.get("failure_guards"))
        if isinstance(set_values.get("applicability"), dict):
            revised.applicability = {**skill.applicability, **set_values["applicability"]}
        if isinstance(set_values.get("input_schema"), dict):
            revised.input_schema = dict(set_values["input_schema"])
        if isinstance(set_values.get("output_schema"), dict):
            revised.output_schema = dict(set_values["output_schema"])
        revised.procedure = procedure_text(revised.procedure_steps) or skill.procedure
        return revised


    def _merge_lists(self, current: list[str], additions: object) -> list[str]:
        merged = list(current)
        values = additions if isinstance(additions, list) else self._split_trigger_text(str(additions or ""))
        for value in values:
            item = str(value).strip()
            if item and item.lower() not in {existing.lower() for existing in merged}:
                merged.append(item)
        return merged

    def _merge_steps(self, current: list[ProcedureStep], additions: object) -> list[ProcedureStep]:
        merged = list(current)
        existing_instructions = {step.instruction.lower() for step in merged}
        for step in normalize_procedure_steps(additions if isinstance(additions, list) else []):
            if step.instruction.lower() not in existing_instructions:
                merged.append(step)
                existing_instructions.add(step.instruction.lower())
        return normalize_procedure_steps(merged)

    def _steps(self, skill: Skill) -> list[ProcedureStep]:
        if skill.procedure_steps:
            return list(skill.procedure_steps)
        return normalize_procedure_steps([], skill.procedure)

    def _split_trigger_text(self, value: str) -> list[str]:
        parts = re.split(r"[,;。\n]+", value)
        return [part.strip() for part in parts if part.strip()]
