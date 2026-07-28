from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from co_evolution.schemas import Skill, SkillEditProposal


@dataclass
class ProbeResult:
    accepted: bool
    reason: str


class ProbeRunner(Protocol):
    def compare_refine(self, old_skill: Skill, new_skill: Skill, edit: SkillEditProposal) -> ProbeResult:
        ...


class CheapProxyProbeRunner:
    """Local proxy for counterfactual validation.

    It does not run task rollouts. It only rejects obviously empty or
    non-informative rewrites.
    """

    def compare_refine(self, old_skill: Skill, new_skill: Skill, edit: SkillEditProposal) -> ProbeResult:
        changed_procedure = (
            new_skill.procedure.strip()
            and new_skill.procedure.strip() != old_skill.procedure.strip()
        )
        changed_trigger = new_skill.trigger != old_skill.trigger
        changed_guards = new_skill.failure_guards != old_skill.failure_guards
        preserves_trigger = bool(
            set(item.lower() for item in old_skill.trigger)
            & set(item.lower() for item in new_skill.trigger)
        )
        evidence_text = " ".join(str(value) for value in edit.evidence.values()).lower()
        procedure_text = " ".join(
            [new_skill.procedure, *new_skill.trigger, *new_skill.failure_guards]
        ).lower()
        reflects_evidence = any(
            token in procedure_text
            for token in ["reason", "failure", "protocol", "trajectory", "refinement", "experience"]
        )
        changed_content = bool(changed_procedure or changed_trigger or changed_guards)
        accepted = bool(changed_content and preserves_trigger and (reflects_evidence or evidence_text))
        reason = "proxy refine validation passed" if accepted else "proxy refine validation rejected weak rewrite"
        return ProbeResult(accepted=accepted, reason=reason)
