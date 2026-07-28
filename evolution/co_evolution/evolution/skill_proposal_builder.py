from __future__ import annotations

from co_evolution.evolution.self_experience_adapter import SkillReflection
from co_evolution.schemas import Evaluation, Skill, SkillEditProposal, Trajectory


class SkillProposalBuilder:
    """Translate structured self-experience into lifecycle proposals."""

    def build(
        self,
        trajectory: Trajectory,
        reflections: list[SkillReflection],
    ) -> list[SkillEditProposal]:
        proposals: list[SkillEditProposal] = []
        for reflection in reflections:
            if reflection.action == "create":
                proposals.append(self._create_proposal(trajectory.task_id, reflection))
            elif reflection.action in {"retain", "refine", "retire"}:
                proposals.append(
                    SkillEditProposal(
                        action=reflection.action,
                        agent_id=reflection.agent_id,
                        evidence_task_id=trajectory.task_id,
                        target_skill_id=reflection.skill_id,
                        proposed_patch=dict(reflection.proposed_patch),
                        evidence=reflection.to_dict(),
                        probe_tasks=[f"probe::{reflection.subtask_id}::similar_task"],
                    )
                )
        return proposals

    def _create_proposal(self, task_id: str, reflection: SkillReflection) -> SkillEditProposal:
        if reflection.candidate_skill:
            return self._full_candidate_proposal(task_id, reflection)
        patch = reflection.patch
        set_values = patch.get("legacy_set", {}) if isinstance(patch.get("legacy_set", {}), dict) else {}
        additions = patch.get("add", {}) if isinstance(patch.get("add", {}), dict) else {}
        triggers = self._string_list(additions.get("trigger"))
        steps = self._steps(additions.get("procedure_steps"))
        guards = self._string_list(additions.get("failure_guards"))
        applicability = dict(reflection.applicability)
        applicability.update(set_values.get("applicability", {}) if isinstance(set_values.get("applicability", {}), dict) else {})
        candidate = Skill(
            id=f"candidate_{task_id}_{reflection.agent_id}_{reflection.subtask_id}",
            name=str(set_values.get("name") or f"Private skill candidate for {reflection.agent_id}"),
            scope="candidate",
            trigger=triggers,
            procedure="\n".join(step["instruction"] for step in steps),
            owner_agent=reflection.agent_id,
            input_schema=dict(set_values.get("input_schema", {})) if isinstance(set_values.get("input_schema", {}), dict) else {},
            output_schema=dict(set_values.get("output_schema", {})) if isinstance(set_values.get("output_schema", {}), dict) else {},
            applicability=applicability,
            procedure_steps=steps,
            failure_guards=guards,
            status="pending",
            metadata={
                "owner_agent": reflection.agent_id,
                "subtask_id": reflection.subtask_id,
                "self_experience": reflection.to_dict(),
            },
        )
        return SkillEditProposal(
            action="create",
            agent_id=reflection.agent_id,
            evidence_task_id=task_id,
            candidate_skill=candidate,
            evidence=reflection.to_dict(),
            probe_tasks=[f"probe::{reflection.subtask_id}::similar_task"],
        )

    def _full_candidate_proposal(self, task_id: str, reflection: SkillReflection) -> SkillEditProposal:
        spec = reflection.candidate_skill or {}
        steps = self._steps(spec.get("procedure_steps"))
        candidate = Skill(
            id=f"candidate_{task_id}_{reflection.agent_id}_{reflection.subtask_id}",
            name=str(spec["name"]),
            scope="candidate",
            trigger=self._string_list(spec.get("trigger")),
            procedure="\n".join(step["instruction"] for step in steps),
            owner_agent=reflection.agent_id,
            input_schema=dict(spec.get("input_schema", {})),
            output_schema=dict(spec.get("output_schema", {})),
            applicability={
                **dict(spec.get("applicability", {})),
                **dict(reflection.applicability),
            },
            procedure_steps=steps,
            failure_guards=self._string_list(spec.get("failure_guards")),
            status="pending",
            metadata={
                "owner_agent": reflection.agent_id,
                "subtask_id": reflection.subtask_id,
                "creation_source": "llm_candidate_skill_spec",
                "self_experience": reflection.to_dict(),
            },
        )
        return SkillEditProposal(
            action="create", agent_id=reflection.agent_id, evidence_task_id=task_id,
            candidate_skill=candidate, evidence=reflection.to_dict(),
            probe_tasks=[f"probe::{reflection.subtask_id}::similar_task"],
        )

    def _string_list(self, value: object) -> list[str]:
        if not isinstance(value, list):
            return []
        return [str(item).strip() for item in value if str(item).strip()]

    def _steps(self, value: object) -> list[dict[str, str]]:
        if not isinstance(value, list):
            return []
        steps: list[dict[str, str]] = []
        for index, item in enumerate(value, start=1):
            if isinstance(item, dict):
                instruction = str(item.get("instruction", "")).strip()
                step_id = str(item.get("step_id", f"step_{index}")).strip()
            else:  # Compatibility with old reflection logs.
                instruction, step_id = str(item).strip(), f"step_{index}"
            if instruction:
                steps.append({"step_id": step_id or f"step_{index}", "instruction": instruction})
        return steps
