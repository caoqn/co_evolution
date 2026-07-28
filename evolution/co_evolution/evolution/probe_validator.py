from __future__ import annotations

import json
import re

from co_evolution.schemas import Skill, SkillEditProposal


class ProbeValidator:
    def validate(self, candidates: list[Skill]) -> list[Skill]:
        return [skill for skill in candidates if skill.procedure.strip() and skill.trigger]

    def validate_edits(self, edits: list[SkillEditProposal]) -> list[SkillEditProposal]:
        for edit in edits:
            reason = self._decision_rejection_reason(edit)
            if reason:
                edit.status = "rejected"
                edit.rejection_reason = reason
            elif edit.action == "retain" and edit.target_skill_id:
                edit.status = "accepted"
            elif edit.action == "retire" and edit.target_skill_id:
                edit.status = "accepted"
            elif edit.action == "create" and edit.candidate_skill and self._valid_candidate(edit.candidate_skill):
                specificity_reason = self._candidate_specificity_reason(edit.candidate_skill)
                if specificity_reason:
                    edit.status = "rejected"
                    edit.rejection_reason = specificity_reason
                else:
                    grounding_reason = self._candidate_grounding_reason(edit)
                    if grounding_reason:
                        edit.status = "rejected"
                        edit.rejection_reason = grounding_reason
                    else:
                        edit.status = "accepted"
            elif edit.action == "refine" and edit.target_skill_id and self._valid_patch(edit.proposed_patch):
                edit.status = "accepted"
            else:
                edit.status = "rejected"
                edit.rejection_reason = "edit is incomplete or violates the skill mutation schema"
        return edits

    def _decision_rejection_reason(self, edit: SkillEditProposal) -> str:
        """Reject under-specified new management decisions before they touch a bank."""
        reflection = edit.evidence
        if not reflection.get("strict_decision"):
            return ""
        reason = str(reflection.get("reason", "")).strip()
        evidence = reflection.get("evidence", {})
        decision = reflection.get("decision")
        if decision not in {"propose", "refine", "keep"}:
            return "unknown skill-management decision"
        if len(reason) < 12:
            return "decision reason is too short to justify a reusable skill change"
        if not isinstance(evidence, dict):
            return "decision has no structured trajectory evidence"
        facts = evidence.get("trajectory_facts")
        assessment = str(evidence.get("skill_assessment", "")).strip()
        if not isinstance(facts, list) or not facts:
            return "decision must cite at least one trajectory fact"
        if not assessment:
            return "decision must assess coverage by the selected skill or bank"
        if decision == "keep" and not edit.target_skill_id:
            return "keep requires a selected skill whose coverage can be assessed"
        if decision == "refine" and not edit.target_skill_id:
            return "refine requires a selected skill"
        return ""

    def _valid_candidate(self, skill: Skill) -> bool:
        return bool(
            skill.name.strip()
            and skill.applicability
            and skill.trigger
            and (skill.procedure_steps or skill.procedure.strip())
            and isinstance(skill.input_schema, dict)
            and isinstance(skill.output_schema, dict)
        )

    def _valid_patch(self, patch: dict[str, object]) -> bool:
        additions = patch.get("add", {})
        legacy_set = patch.get("legacy_set", {})
        if not isinstance(additions, dict) or not isinstance(legacy_set, dict):
            return False
        allowed_additions = {"trigger", "procedure_steps", "failure_guards"}
        return bool(set(additions).issubset(allowed_additions) and (additions or legacy_set))

    def _candidate_specificity_reason(self, skill: Skill) -> str:
        generic_triggers = {
            "appworld_failure_recovery",
            "incomplete_completion_evidence",
            "task_failure",
            "verification_needed",
            "general_recovery",
        }
        normalized_triggers = {item.strip().lower() for item in skill.trigger if item.strip()}
        if normalized_triggers and normalized_triggers.issubset(generic_triggers):
            return "candidate triggers do not identify a discriminative task state"
        steps = skill.procedure_steps
        generic_verbs = ("inspect", "identify", "obtain", "recover", "verify", "complete")
        compact = [step.instruction.strip().lower() for step in steps]
        if compact and all(any(text.startswith(verb) for verb in generic_verbs) and len(text.split()) < 14 for text in compact):
            return "candidate procedure is an underspecified generic recovery checklist"
        return ""

    def _candidate_grounding_reason(self, edit: SkillEditProposal) -> str:
        skill = edit.candidate_skill
        if skill is None:
            return ""
        candidate_text = " ".join(
            [skill.procedure, *[step.instruction for step in skill.procedure_steps]]
        ).lower()
        evidence_text = json.dumps(edit.evidence, ensure_ascii=False).lower()
        api_pattern = r"\b(?:apis\.)?[a-z][a-z0-9_]*\.[a-z][a-z0-9_]*\b"
        candidate_apis = {item.removeprefix("apis.") for item in re.findall(api_pattern, candidate_text)}
        evidence_apis = {item.removeprefix("apis.") for item in re.findall(api_pattern, evidence_text)}
        unsupported = sorted(candidate_apis - evidence_apis)
        if unsupported:
            return "candidate invents API operations not grounded in trajectory evidence: " + ", ".join(unsupported)
        return ""
