from __future__ import annotations

import json
import re
from typing import Callable

from co_evolution.llm.client import LLMClient, chat_for_json
from co_evolution.schemas import Skill, Trajectory
from .self_experience_adapter import AgentSkillExperience, SelfExperienceAdapter, SkillReflection


class LLMSkillBuilder:
    """Turn grounded agent experiences into schema-constrained skill proposals."""

    def __init__(self, llm_client: LLMClient | None, normalizer: SelfExperienceAdapter) -> None:
        self.llm_client = llm_client
        self.normalizer = normalizer
        self.diagnostics: list[dict[str, str]] = []

    def build(
        self,
        trajectory: Trajectory,
        experiences: list[AgentSkillExperience],
        skill_lookup: Callable[[str], Skill | None],
        existing_skills: list[Skill],
    ) -> list[SkillReflection]:
        self.diagnostics = []
        results: list[SkillReflection] = []
        for experience in experiences:
            selected = skill_lookup(experience.skill_id) if experience.skill_id else None
            if experience.legacy_payload is not None:
                reflection = self.normalizer.normalize_builder_output(
                    experience.legacy_payload, experience, trajectory, selected
                )
            elif self.llm_client is None:
                reflection = None
            else:
                payload = self._generate(experience, selected, existing_skills)
                reflection = self.normalizer.normalize_builder_output(
                    payload, experience, trajectory, selected
                )
                if payload is not None and reflection is None:
                    candidate = payload.get("candidate_skill")
                    self.diagnostics.append(
                        {
                            "agent_id": experience.agent_id,
                            "subtask_id": experience.subtask_id,
                            "status": "normalization_rejected",
                            "decision": str(payload.get("decision", "")),
                            "candidate_type": type(candidate).__name__,
                            "candidate_keys": ",".join(sorted(candidate)) if isinstance(candidate, dict) else "",
                        }
                    )
                if reflection is not None:
                    assessment = str(reflection.evidence.get("skill_assessment", "")).strip()
                    reflection.evidence = dict(experience.evidence)
                    reflection.evidence["skill_assessment"] = assessment
                    reflection.evidence["agent_experience"] = experience.to_dict()
                    if experience.skill_signal in {"covered", "no_reusable_lesson"} and reflection.decision != "keep":
                        reflection = None
            if reflection is not None:
                # Runtime-owned role/environment identity overrides builder text.
                # The LLM may specialize preconditions, but cannot rename an agent role.
                reflection.applicability = {
                    **reflection.applicability,
                    **experience.applicability,
                }
                results.append(reflection)
        return results

    def _generate(
        self,
        experience: AgentSkillExperience,
        selected_skill: Skill | None,
        existing_skills: list[Skill],
    ) -> dict[str, object] | None:
        nearest = self._nearest_skills(experience, existing_skills)
        prompt = {
            "agent_experience": experience.to_dict(),
            "selected_skill": self._skill_payload(selected_skill),
            "nearest_existing_skills": [self._skill_payload(skill) for skill in nearest],
            "instruction": (
                "Act as a Skill Builder, not as the executing agent. Convert only the grounded agent "
                "experience into one decision: propose, refine, or keep. Return JSON only with decision, "
                "issue_type, reason, evidence, applicability, patch, and candidate_skill. Copy the source "
                "trajectory_facts into evidence and add skill_assessment explaining the coverage gap. "
                "For propose, candidate_skill must contain name, applicability, trigger, procedure_steps, "
                "input_schema, output_schema, and failure_guards. Make triggers discriminate the concrete "
                "precondition or failure state. Make procedure steps preserve the observed state/action/"
                "outcome detail while removing task-instance identifiers. Do not emit a generic inspect/"
                "recover/verify template. For refine, candidate_skill must be null and patch may only add "
                "trigger, procedure_steps, or failure_guards to the selected skill. Use keep when there is "
                "no reusable lesson or an existing skill already covers it. Never invent unsupported steps. "
                "Never name a concrete API operation unless that exact API appears in the agent experience; "
                "use an abstract capability-level instruction when the required operation was not observed. "
                "Every proposed procedure must be executable by this agent under the tool capabilities "
                "recorded in its experience. If the root cause belongs to an upstream agent and this agent "
                "has no observed recovery capability, use keep rather than inventing a downstream recovery skill. "
                "Do not choose keep merely because a broad seed skill has the same role or trigger. When "
                "a seed skill lacks a concrete, reusable precondition/state/action pattern grounded in the "
                "experience, propose a private specialization instead of rewriting the seed. "
                "evidence must be an object exactly shaped as {trajectory_facts: [{source: string, fact: "
                "string}], skill_assessment: string}; it must not be a list. patch must be shaped as "
                "{add: {}} for propose/keep. Keep candidate skills compact: 2-4 procedure steps."
            ),
        }
        try:
            response = chat_for_json(
                self.llm_client,
                [
                    {"role": "system", "content": "You are the post-task Skill Builder."},
                    {"role": "user", "content": json.dumps(prompt, ensure_ascii=False)},
                ],
                temperature=0.1,
                max_tokens=2400,
            )
        except Exception as exc:
            self.diagnostics.append(
                {
                    "agent_id": experience.agent_id,
                    "subtask_id": experience.subtask_id,
                    "status": "llm_error",
                    "error_type": type(exc).__name__,
                    "error": str(exc)[:500],
                }
            )
            return None
        payload, parse_error = self._parse_json(response)
        if payload is None:
            payload = self._repair_json(response, experience)
        if payload is None:
            self.diagnostics.append(
                {
                    "agent_id": experience.agent_id,
                    "subtask_id": experience.subtask_id,
                    "status": "parse_error",
                    "error": parse_error[:500],
                    "response_preview": response[:500],
                }
            )
            return None
        return payload

    def _parse_json(self, response: str) -> tuple[dict[str, object] | None, str]:
        start, end = response.find("{"), response.rfind("}")
        if start < 0 or end <= start:
            return None, "response does not contain a complete JSON object"
        try:
            payload = json.loads(response[start : end + 1])
        except json.JSONDecodeError as exc:
            return None, str(exc)
        return (payload, "") if isinstance(payload, dict) else (None, "JSON payload is not an object")

    def _repair_json(
        self, response: str, experience: AgentSkillExperience
    ) -> dict[str, object] | None:
        try:
            repaired = chat_for_json(
                self.llm_client,
                [
                    {
                        "role": "system",
                        "content": "Repair malformed JSON without changing the proposed skill's semantics.",
                    },
                    {
                        "role": "user",
                        "content": (
                            "Return one valid JSON object only. evidence must be an object with "
                            "trajectory_facts and skill_assessment. Preserve grounded facts and do not add "
                            "new skill steps. Malformed Skill Builder response:\n" + response
                        ),
                    },
                ],
                temperature=0.0,
                max_tokens=2400,
            )
        except Exception as exc:
            self.diagnostics.append(
                {
                    "agent_id": experience.agent_id,
                    "subtask_id": experience.subtask_id,
                    "status": "repair_error",
                    "error_type": type(exc).__name__,
                    "error": str(exc)[:500],
                }
            )
            return None
        payload, _ = self._parse_json(repaired)
        return payload

    def _nearest_skills(
        self, experience: AgentSkillExperience, skills: list[Skill], limit: int = 5
    ) -> list[Skill]:
        query = self._tokens(json.dumps(experience.to_dict(), ensure_ascii=False))
        ranked: list[tuple[float, Skill]] = []
        for skill in skills:
            text = " ".join([skill.name, *skill.trigger, skill.procedure])
            tokens = self._tokens(text)
            overlap = len(query & tokens) / max(1, len(query | tokens))
            role_match = 0.2 if skill.owner_agent == experience.agent_id else 0.0
            ranked.append((overlap + role_match, skill))
        ranked.sort(key=lambda item: item[0], reverse=True)
        return [skill for score, skill in ranked[:limit] if score > 0]

    def _tokens(self, text: str) -> set[str]:
        return {token for token in re.findall(r"[a-zA-Z0-9_]{3,}", text.lower())}

    def _skill_payload(self, skill: Skill | None) -> dict[str, object] | None:
        if skill is None:
            return None
        return {
            "id": skill.id,
            "name": skill.name,
            "owner_agent": skill.owner_agent,
            "trigger": skill.trigger,
            "applicability": skill.applicability,
            "procedure_steps": [
                {"step_id": step.step_id, "instruction": step.instruction}
                for step in skill.procedure_steps
            ],
            "procedure": skill.procedure,
            "failure_guards": skill.failure_guards,
            "status": skill.status,
            "is_seed_skill": bool(skill.metadata.get("seed_skill")),
        }
