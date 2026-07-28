from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Literal, Protocol

from co_evolution.llm.client import LLMClient, chat_for_json
from co_evolution.schemas import Skill, SkillCall, Trajectory, normalize_procedure_steps


ReflectionAction = Literal["create", "refine", "retain", "retire", "no_update"]
SkillManagementDecision = Literal["propose", "refine", "keep"]


@dataclass
class AgentSkillExperience:
    """Evidence-rich agent reflection before any skill-bank decision is made."""

    agent_id: str
    subtask_id: str
    skill_id: str | None
    evidence_task_id: str
    analysis: dict[str, Any] = field(default_factory=dict)
    evidence: dict[str, Any] = field(default_factory=dict)
    applicability: dict[str, Any] = field(default_factory=dict)
    skill_signal: str = "unspecified"
    reusable_pattern: str = ""
    suggested_change: dict[str, Any] = field(default_factory=dict)
    legacy_payload: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass
class SkillReflection:
    agent_id: str
    subtask_id: str
    skill_id: str | None
    action: ReflectionAction
    decision: SkillManagementDecision
    strict_decision: bool
    issue_type: str
    reason: str
    evidence_task_id: str
    evidence: dict[str, Any] = field(default_factory=dict)
    applicability: dict[str, Any] = field(default_factory=dict)
    patch: dict[str, Any] = field(default_factory=dict)
    candidate_skill: dict[str, Any] | None = None

    @property
    def proposed_patch(self) -> dict[str, Any]:
        """Compatibility alias for older proposal consumers."""
        return self.patch

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


class ReflectionProvider(Protocol):
    def reflect(
        self,
        call: SkillCall,
        trajectory: Trajectory,
        skill: Skill | None,
    ) -> dict[str, Any] | None:
        ...


class LLMReflectionProvider:
    """Ask the executing agent for detailed evidence, not a finished skill."""

    def __init__(self, llm_client: LLMClient) -> None:
        self.llm_client = llm_client
        self.diagnostics: list[dict[str, str]] = []

    def reflect(
        self,
        call: SkillCall,
        trajectory: Trajectory,
        skill: Skill | None,
    ) -> dict[str, Any] | None:
        prompt = {
            "agent_id": call.agent_id,
            "subtask_id": call.subtask_id,
            "selected_skill": self._skill_payload(skill),
            "input": self._compact(call.input_text, 4000),
            "output": self._compact(call.output_text, 3000),
            "task_failures": trajectory.failures,
            "environment_events": self._compact(json.dumps(trajectory.environment_events, ensure_ascii=False), 3500),
            "evaluator_feedback": trajectory.metadata.get("skill_management_evaluation", {}),
            "instruction": (
                "Reflect in detail only on your own task-solving experience. Do not discuss team "
                "composition or inter-agent handoffs, and do not write a finished skill or choose a "
                "skill-bank operation. Return JSON only with analysis, evidence, applicability, "
                "skill_signal, reusable_pattern, and suggested_change. analysis must include task_goal, "
                "approach_taken, effective_actions, ineffective_actions, decision_points, root_cause, "
                "and better_strategy. evidence must include a non-empty trajectory_facts list of "
                "{source, fact}; every fact must be grounded in the supplied input, output, failure, "
                "environment event, or evaluator feedback. skill_signal must be exactly one of "
                "new_reusable_pattern, selected_skill_gap, covered, or no_reusable_lesson. "
                "root_cause must identify the earliest observed local cause, its immediate effect on "
                "this agent, and the resulting task impact; do not merely repeat the final evaluator "
                "score or 'task not completed'. better_strategy must stay within the temporary tool "
                "capabilities shown in the supplied input. "
                "reusable_pattern must state a concrete state/action/outcome pattern, not generic advice "
                "such as inspect, recover, or verify. suggested_change may describe triggers, procedure "
                "steps, or failure guards, but must not contain a candidate_skill. Do not invent evidence."
            ),
        }
        try:
            response = chat_for_json(
                self.llm_client,
                [
                    {"role": "system", "content": f"You are {call.agent_id} reflecting on your completed work."},
                    {"role": "user", "content": json.dumps(prompt, ensure_ascii=False)},
                ],
                temperature=0.1,
                max_tokens=2200,
            )
        except Exception as exc:
            self.diagnostics.append(
                {
                    "agent_id": call.agent_id,
                    "subtask_id": call.subtask_id,
                    "status": "llm_error",
                    "error_type": type(exc).__name__,
                    "error": str(exc)[:500],
                }
            )
            return None
        payload = self._extract_json(response)
        if payload is None:
            payload = self._repair_json(response, call)
        if payload is None:
            self.diagnostics.append(
                {
                    "agent_id": call.agent_id,
                    "subtask_id": call.subtask_id,
                    "status": "parse_error",
                    "response_preview": response[:500],
                }
            )
        return payload

    def _repair_json(self, response: str, call: SkillCall) -> dict[str, Any] | None:
        try:
            repaired = chat_for_json(
                self.llm_client,
                [
                    {
                        "role": "system",
                        "content": "Repair malformed JSON without adding, removing, or changing semantic claims.",
                    },
                    {
                        "role": "user",
                        "content": (
                            "Return one valid JSON object only. Preserve the original reflection fields and "
                            "content. The required top-level fields are analysis, evidence, applicability, "
                            "skill_signal, reusable_pattern, and suggested_change. Malformed response:\n"
                            + response
                        ),
                    },
                ],
                temperature=0.0,
                max_tokens=2200,
            )
        except Exception:
            return None
        return self._extract_json(repaired)

    def _skill_payload(self, skill: Skill | None) -> dict[str, Any] | None:
        if skill is None:
            return None
        return {
            "id": skill.id,
            "name": skill.name,
            "trigger": skill.trigger,
            "applicability": skill.applicability,
            "procedure_steps": [
                {"step_id": step.step_id, "instruction": step.instruction}
                for step in skill.procedure_steps
            ],
            "procedure": skill.procedure,
            "failure_guards": skill.failure_guards,
        }

    def _extract_json(self, response: str) -> dict[str, Any] | None:
        start, end = response.find("{"), response.rfind("}")
        if start < 0 or end <= start:
            return None
        try:
            payload = json.loads(response[start : end + 1])
        except json.JSONDecodeError:
            return None
        return payload if isinstance(payload, dict) else None

    def _compact(self, value: str, limit: int) -> str:
        if len(value) <= limit:
            return value
        head = int(limit * 0.7)
        tail = limit - head
        return f"{value[:head]}\n...[truncated]...\n{value[-tail:]}"


class SelfExperienceAdapter:
    """Normalize agent-authored reflections; never infer update actions from scores."""

    def __init__(self, reflection_provider: ReflectionProvider | None = None) -> None:
        self.reflection_provider = reflection_provider
        self.diagnostics: list[dict[str, str]] = []

    def to_skill_reflections(
        self,
        trajectory: Trajectory,
        skill_lookup: Callable[[str], Skill | None] | None = None,
        calls: list[SkillCall] | None = None,
    ) -> list[SkillReflection]:
        reflections: list[SkillReflection] = []
        if not self.reflection_provider:
            return reflections
        for call in calls if calls is not None else trajectory.skill_calls:
            skill = skill_lookup(call.skill_id) if skill_lookup and call.skill_id else None
            payload = self.reflection_provider.reflect(call, trajectory, skill)
            reflection = self._normalise(payload, call, trajectory, skill)
            if reflection:
                reflections.append(reflection)
        return reflections

    def to_skill_experiences(
        self,
        trajectory: Trajectory,
        skill_lookup: Callable[[str], Skill | None] | None = None,
        calls: list[SkillCall] | None = None,
    ) -> list[AgentSkillExperience]:
        self.diagnostics = []
        experiences: list[AgentSkillExperience] = []
        if not self.reflection_provider:
            return experiences
        for call in calls if calls is not None else trajectory.skill_calls:
            skill = skill_lookup(call.skill_id) if skill_lookup and call.skill_id else None
            payload = self.reflection_provider.reflect(call, trajectory, skill)
            experience = self._normalise_experience(payload, call, trajectory)
            if experience:
                experiences.append(experience)
            elif payload is not None:
                self.diagnostics.append(
                    {
                        "agent_id": call.agent_id,
                        "subtask_id": call.subtask_id,
                        "status": "normalization_rejected",
                        "payload_keys": ",".join(sorted(payload)),
                    }
                )
        return experiences

    def _normalise_experience(
        self,
        payload: dict[str, Any] | None,
        call: SkillCall,
        trajectory: Trajectory,
    ) -> AgentSkillExperience | None:
        if not isinstance(payload, dict):
            return None
        # Existing reflection logs and deterministic test providers remain readable.
        if "decision" in payload or "action" in payload or "candidate_skill" in payload:
            return AgentSkillExperience(
                agent_id=call.agent_id,
                subtask_id=call.subtask_id,
                skill_id=call.skill_id,
                evidence_task_id=trajectory.task_id,
                legacy_payload=dict(payload),
            )
        analysis = payload.get("analysis")
        evidence = payload.get("evidence")
        raw_applicability = payload.get("applicability", {})
        suggested_change = payload.get("suggested_change", {})
        signal = str(payload.get("skill_signal", "")).strip()
        reusable_pattern = str(payload.get("reusable_pattern", "")).strip()
        if not isinstance(analysis, dict) or not isinstance(evidence, dict):
            return None
        if not isinstance(raw_applicability, dict) or not isinstance(suggested_change, dict):
            return None
        applicability = {"role": call.agent_id, **raw_applicability}
        facts = evidence.get("trajectory_facts")
        if not isinstance(facts, list) or not any(isinstance(item, dict) and str(item.get("fact", "")).strip() for item in facts):
            return None
        if not self._facts_are_grounded(facts, call, trajectory):
            return None
        if signal not in {"new_reusable_pattern", "selected_skill_gap", "covered", "no_reusable_lesson"}:
            return None
        if signal in {"new_reusable_pattern", "selected_skill_gap"} and len(reusable_pattern) < 20:
            return None
        return AgentSkillExperience(
            agent_id=call.agent_id,
            subtask_id=call.subtask_id,
            skill_id=call.skill_id,
            evidence_task_id=trajectory.task_id,
            analysis=dict(analysis),
            evidence=dict(evidence),
            applicability=dict(applicability),
            skill_signal=signal,
            reusable_pattern=reusable_pattern,
            suggested_change=dict(suggested_change),
        )

    def _facts_are_grounded(
        self,
        facts: list[object],
        call: SkillCall,
        trajectory: Trajectory,
    ) -> bool:
        context = " ".join(
            [
                str(call.input_text or ""),
                str(call.output_text or ""),
                json.dumps(trajectory.failures, ensure_ascii=False),
                json.dumps(trajectory.environment_events, ensure_ascii=False),
                json.dumps(trajectory.metadata.get("skill_management_evaluation", {}), ensure_ascii=False),
            ]
        ).lower()
        context_tokens = set(re.findall(r"[a-z0-9_]{4,}", context))
        grounded = 0
        for item in facts:
            if not isinstance(item, dict):
                continue
            fact = str(item.get("fact", "")).strip().lower()
            source = str(item.get("source", "")).strip()
            if not fact or not source:
                continue
            if fact in context:
                grounded += 1
                continue
            fact_tokens = set(re.findall(r"[a-z0-9_]{4,}", fact))
            if fact_tokens and len(fact_tokens & context_tokens) / len(fact_tokens) >= 0.35:
                grounded += 1
        return grounded > 0

    def normalize_builder_output(
        self,
        payload: dict[str, Any] | None,
        experience: AgentSkillExperience,
        trajectory: Trajectory,
        selected_skill: Skill | None,
    ) -> SkillReflection | None:
        call = SkillCall(
            agent_id=experience.agent_id,
            skill_id=experience.skill_id,
            subtask_id=experience.subtask_id,
            input_text="",
            output_text="",
        )
        return self._normalise(payload, call, trajectory, selected_skill)

    def _normalise(
        self,
        payload: dict[str, Any] | None,
        call: SkillCall,
        trajectory: Trajectory,
        selected_skill: Skill | None = None,
    ) -> SkillReflection | None:
        if not isinstance(payload, dict):
            return None
        raw_decision = payload.get("decision")
        strict_decision = raw_decision is not None
        if strict_decision:
            decision = str(raw_decision)
            action_by_decision: dict[str, ReflectionAction] = {
                "propose": "create", "refine": "refine", "keep": "retain",
            }
            action = action_by_decision.get(decision)
            if action is None:
                return None
        else:
            # Old reflection logs remain readable, but all new LLM reflections use
            # the stricter three-way decision contract above.
            action = str(payload.get("action", "no_update"))
            decision_by_action: dict[str, SkillManagementDecision] = {
                "create": "propose", "refine": "refine", "retain": "keep", "retire": "keep",
            }
            decision = decision_by_action.get(action)
        if action not in {"create", "refine", "retain", "retire", "no_update"} or decision is None:
            return None
        # Accept legacy payloads with target=skill, but never route other targets here.
        legacy_target = payload.get("target")
        if legacy_target not in {None, "skill", "no_update"}:
            return None
        if action == "no_update":
            return None
        if not strict_decision and action in {"refine", "retain", "retire"} and not call.skill_id:
            return None
        evidence = payload.get("evidence", {})
        applicability = payload.get("applicability", {})
        patch = payload.get("patch", payload.get("proposed_patch", {}))
        patch = self._normalize_patch(patch)
        if not isinstance(evidence, dict) or not isinstance(applicability, dict) or patch is None:
            return None
        candidate_skill = self._normalize_candidate_skill(
            payload.get("candidate_skill"),
            call.agent_id,
            applicability,
            inherited_triggers=selected_skill.trigger if selected_skill else [],
        )
        if strict_decision and decision == "propose" and candidate_skill is None:
            return None
        return SkillReflection(
            agent_id=call.agent_id,
            subtask_id=call.subtask_id,
            skill_id=call.skill_id,
            action=action,
            decision=decision,
            strict_decision=strict_decision,
            issue_type=str(payload.get("issue_type", "unspecified")),
            reason=str(payload.get("reason", "")).strip(),
            evidence_task_id=trajectory.task_id,
            evidence=evidence,
            applicability=applicability,
            patch=patch,
            candidate_skill=candidate_skill,
        )

    def _normalize_patch(self, value: object) -> dict[str, Any] | None:
        if not isinstance(value, dict):
            return None
        additions = value.get("add", {})
        if not isinstance(additions, dict):
            return None
        # Legacy set is accepted only while existing banks/reflection logs are migrated.
        legacy_set = value.get("set", {})
        if legacy_set and not isinstance(legacy_set, dict):
            return None
        normalized_add: dict[str, Any] = {}
        if "trigger" in additions:
            triggers = additions["trigger"]
            normalized_add["trigger"] = triggers if isinstance(triggers, list) else [str(triggers)]
        if "procedure_steps" in additions:
            normalized_add["procedure_steps"] = [
                {"step_id": step.step_id, "instruction": step.instruction}
                for step in normalize_procedure_steps(
                    additions["procedure_steps"] if isinstance(additions["procedure_steps"], list) else []
                )
            ]
        if "failure_guards" in additions:
            guards = additions["failure_guards"]
            guards = guards if isinstance(guards, list) else [guards]
            normalized_add["failure_guards"] = [
                self._normalise_failure_guard(item) for item in guards
                if self._normalise_failure_guard(item)
            ]
        normalized: dict[str, Any] = {"add": normalized_add}
        if isinstance(legacy_set, dict) and legacy_set:
            normalized["legacy_set"] = legacy_set
        return normalized

    def _normalise_failure_guard(self, value: object) -> str:
        if isinstance(value, dict):
            condition = str(value.get("condition", "")).strip()
            action = str(value.get("action", "")).strip()
            if condition and action:
                return f"When {condition}, {action}"
            return condition or action
        return str(value).strip()

    def _normalize_candidate_skill(
        self,
        value: object,
        agent_id: str,
        fallback_applicability: dict[str, Any],
        inherited_triggers: list[str] | None = None,
    ) -> dict[str, Any] | None:
        if value is None:
            return None
        if not isinstance(value, dict):
            return None
        name = str(value.get("name", "")).strip()
        applicability = value.get("applicability", fallback_applicability)
        trigger = value.get("trigger", [])
        steps = value.get("procedure_steps", [])
        input_schema = value.get("input_schema", {})
        output_schema = value.get("output_schema", {})
        guards = value.get("failure_guards", [])
        if isinstance(trigger, str):
            trigger = [trigger]
        if (
            not name or not isinstance(applicability, dict) or not isinstance(trigger, list)
            or not isinstance(steps, list) or not isinstance(input_schema, dict)
            or not isinstance(output_schema, dict) or not isinstance(guards, list)
        ):
            return None
        normalized_steps = normalize_procedure_steps(steps)
        normalized_trigger = [str(item).strip() for item in trigger if str(item).strip()]
        for inherited in inherited_triggers or []:
            if inherited and inherited not in normalized_trigger:
                normalized_trigger.append(inherited)
        normalized_guards = [str(item).strip() for item in guards if str(item).strip()]
        if not normalized_trigger or not normalized_steps or not applicability:
            return None
        return {
            "name": name,
            "owner_agent": agent_id,
            "applicability": dict(applicability),
            "trigger": normalized_trigger,
            "procedure_steps": [
                {"step_id": step.step_id, "instruction": step.instruction}
                for step in normalized_steps
            ],
            "input_schema": dict(input_schema),
            "output_schema": dict(output_schema),
            "failure_guards": normalized_guards,
        }
