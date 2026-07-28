from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Any, Literal, Protocol

from co_evolution.llm.client import LLMClient, chat_for_json
from co_evolution.schemas import Agent, Evaluation, Plan, TaskSpec, Trajectory


CollaborationAction = Literal["create", "refine", "retain", "no_update"]


@dataclass
class ProtocolReflection:
    action: CollaborationAction
    from_agent: str
    to_agent: str
    reason: str
    evidence: dict[str, Any] = field(default_factory=dict)
    proposed_patch: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class TeamTemplateReflection:
    action: CollaborationAction
    reason: str
    applicability: dict[str, Any] = field(default_factory=dict)
    role_slots: list[dict[str, Any]] = field(default_factory=list)
    preferred_agents_by_role: dict[str, list[str]] = field(default_factory=dict)
    capability_to_roles: dict[str, str] = field(default_factory=dict)
    evidence: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class CollaborationReflection:
    protocol_updates: list[ProtocolReflection] = field(default_factory=list)
    team_template_update: TeamTemplateReflection | None = None


class CollaborationReflectionProvider(Protocol):
    def reflect(
        self,
        task_type: str,
        task_spec: TaskSpec,
        plan: Plan,
        trajectory: Trajectory,
        evaluation: Evaluation,
        agents: list[Agent],
    ) -> dict[str, Any] | None:
        ...


class LLMCollaborationReflectionProvider:
    """Produce collaboration-only suggestions after a full task has completed."""

    def __init__(self, llm_client: LLMClient) -> None:
        self.llm_client = llm_client
        self.last_diagnostics: dict[str, Any] = {"status": "not_started"}
        self.last_payload: dict[str, Any] | None = None

    def reflect(
        self,
        task_type: str,
        task_spec: TaskSpec,
        plan: Plan,
        trajectory: Trajectory,
        evaluation: Evaluation,
        agents: list[Agent],
    ) -> dict[str, Any] | None:
        self.last_payload = None
        prompt = {
            "task_type": task_type,
            "task": {
                "raw_task": task_spec.raw_task,
                "subtasks": [
                    {
                        "id": subtask.id,
                        "description": subtask.description,
                        "required_role": subtask.required_role,
                        "required_functions": subtask.required_functions,
                        "dependencies": subtask.dependencies,
                    }
                    for subtask in task_spec.subtasks
                ],
            },
            "plan": [
                {"subtask_id": step.subtask_id, "agent_id": step.agent_id, "dependencies": step.dependency}
                for step in plan.steps
            ],
            "handoff_observations": trajectory.handoff_observations,
            "allowed_protocol_edges": [
                {
                    "from_agent": observation.get("from_agent"),
                    "to_agent": observation.get("to_agent"),
                }
                for observation in trajectory.handoff_observations
                if observation.get("evolvable", True)
                and observation.get("from_agent")
                and observation.get("to_agent")
            ],
            "protocol_events": trajectory.protocol_events,
            "runtime_evidence": {
                "action_states": trajectory.metadata.get("runtime_action_states", [])[-8:],
                "capability_replans": trajectory.metadata.get("runtime_capability_replans", [])[-5:],
                "navigation_recoveries": trajectory.metadata.get("runtime_navigation_recoveries", [])[-5:],
                "environment_events": [
                    {
                        "step": event.get("step"),
                        "accepted": event.get("accepted"),
                        "executed": event.get("executed"),
                        "output": self._compact(str(event.get("output", "")), 700),
                    }
                    for event in trajectory.environment_events[-10:]
                ],
            },
            "artifacts": {key: self._compact(str(value), 1800) for key, value in trajectory.artifacts.items()},
            "failures": trajectory.failures,
            "task_score": evaluation.task_score,
            "agents": [
                {"id": agent.id, "role": agent.role, "capabilities": agent.capabilities}
                for agent in agents
            ],
            "instruction": (
                "Reflect only on collaboration, never on an individual agent skill. Return JSON with "
                "protocol_updates and optional team_template_update. A protocol update must contain "
                "action(create/refine/retain/no_update), from_agent, to_agent, reason, evidence, "
                "proposed_patch. proposed_patch may contain instruction, payload_schema, and applicability. "
                "Protocol applicability may contain task_types, apps_all, apps_any, required_functions_all, "
                "required_functions_any, operation_types, keywords_any, and generality. Keep task-specific "
                "API names out of a general protocol; use apps_all or operation_types to scope a convention. A team "
                "template update is optional and should be proposed only for stable team evidence; it "
                "contains action, reason, applicability, role_slots, preferred_agents_by_role, capability_to_roles, evidence. "
                "capability_to_roles maps a required function to a role declared in role_slots. "
                "applicability may contain task_types, required_functions_all, keywords_any, operation_types, min_subtasks, "
                "max_subtasks, and role_match (exact or at_least). role_slots contains role and count. "
                "preferred_agents_by_role maps each represented role to valid agent ids. The template "
                "must not propose a DAG order or handoff protocol. Treat handoff_observations as the "
                "complete record of actual information transfers, including transfers that had no prior "
                "protocol. Use them to create a protocol when a concrete missing, ambiguous, or repeatedly "
                "useful payload convention is visible. protocol_events are only trials of an existing "
                "candidate or active protocol. Propose protocols only between listed team agent ids. "
                "Copy from_agent and to_agent exactly from allowed_protocol_edges; do not use role names. "
                "receiver_status, rework_required, missing_information, receiver_output_summary, and runtime_evidence "
                "are observed execution evidence, not pre-decided blame. Attribute a failure to a handoff only "
                "when the downstream evidence connects it to missing, malformed, or ambiguous upstream information. "
                "A low task score alone is not a handoff failure. "
                "Do not propose changes without concrete trajectory evidence."
            ),
        }
        response, request_errors = self._request_with_retry(
            [
                {"role": "system", "content": "You evaluate information flow and team composition."},
                {"role": "user", "content": json.dumps(prompt, ensure_ascii=False)},
            ],
            temperature=0.1,
            max_tokens=1400,
        )
        if response is None:
            self.last_diagnostics = {
                "status": "llm_error",
                "request_errors": request_errors,
            }
            return None
        payload, parse_status = self._parse_response(response)
        attempts = [{"status": parse_status, "response_chars": len(response)}]
        if payload is None:
            repaired, repair_errors = self._request_with_retry(
                [
                    {
                        "role": "system",
                        "content": (
                            "Repair a collaboration-reflection response into one valid JSON object. "
                            "Preserve its decisions and evidence exactly; do not add a new proposal. "
                            "Return JSON only with protocol_updates as a list and optional "
                            "team_template_update as an object or null."
                        ),
                    },
                    {
                        "role": "user",
                        "content": f"Malformed response:\n{response}",
                    },
                ],
                temperature=0.0,
                max_tokens=1800,
            )
            if repaired is None:
                self.last_diagnostics = {
                    "status": "repair_llm_error",
                    "attempts": attempts,
                    "request_errors": request_errors,
                    "repair_errors": repair_errors,
                }
                return None
            payload, repair_status = self._parse_response(repaired)
            attempts.append({"status": repair_status, "response_chars": len(repaired)})
            if payload is None:
                self.last_diagnostics = {
                    "status": "repair_failed",
                    "attempts": attempts,
                }
                return None
        self.last_diagnostics = {
            "status": "parsed" if len(attempts) == 1 else "parsed_after_repair",
            "attempts": attempts,
            "request_retry_count": len(request_errors),
            "protocol_update_count": len(payload.get("protocol_updates", []))
            if isinstance(payload.get("protocol_updates", []), list)
            else 0,
            "has_team_template_update": isinstance(payload.get("team_template_update"), dict),
        }
        self.last_payload = payload
        return payload

    def _request_with_retry(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float,
        max_tokens: int,
    ) -> tuple[str | None, list[str]]:
        errors: list[str] = []
        for _ in range(2):
            try:
                return (
                    chat_for_json(
                        self.llm_client,
                        messages,
                        temperature=temperature,
                        max_tokens=max_tokens,
                    ),
                    errors,
                )
            except Exception as exc:
                errors.append(type(exc).__name__)
        return None, errors

    def _parse_response(self, response: str) -> tuple[dict[str, Any] | None, str]:
        start, end = response.find("{"), response.rfind("}")
        if start < 0 or end <= start:
            return None, "no_json_object"
        try:
            payload = json.loads(response[start : end + 1])
        except json.JSONDecodeError:
            return None, "invalid_json"
        if not isinstance(payload, dict):
            return None, "non_object_json"
        return payload, "parsed"

    def _compact(self, value: str, limit: int) -> str:
        if len(value) <= limit:
            return value
        return f"{value[:1200]}\n...[truncated]...\n{value[-(limit - 1200):]}"


class CollaborationReflectionAdapter:
    def __init__(self, provider: CollaborationReflectionProvider | None = None) -> None:
        self.provider = provider
        self.last_diagnostics: dict[str, Any] = {"status": "provider_disabled"}

    def reflect(
        self,
        task_type: str,
        task_spec: TaskSpec,
        plan: Plan,
        trajectory: Trajectory,
        evaluation: Evaluation,
        agents: list[Agent],
    ) -> CollaborationReflection:
        if not self.provider:
            return CollaborationReflection()
        payload = self.provider.reflect(task_type, task_spec, plan, trajectory, evaluation, agents)
        diagnostics = getattr(self.provider, "last_diagnostics", {})
        self.last_diagnostics = (
            dict(diagnostics) if isinstance(diagnostics, dict) else {"status": "unknown"}
        )
        if not isinstance(payload, dict):
            return CollaborationReflection()
        allowed_agent_ids = {agent.id for agent in agents}
        raw_protocols = [
            item for item in payload.get("protocol_updates", []) if isinstance(item, dict)
        ]
        normalized_protocols = [
            self._normalize_protocol_payload(item, agents, trajectory.handoff_observations)
            for item in raw_protocols
        ]
        protocols = [self._protocol(item, allowed_agent_ids) for item in normalized_protocols]
        normalized_count = sum(
            raw.get("from_agent") != normalized.get("from_agent")
            or raw.get("to_agent") != normalized.get("to_agent")
            for raw, normalized in zip(raw_protocols, normalized_protocols)
        )
        normalized_evidence_count = sum(
            raw.get("evidence") != normalized.get("evidence")
            for raw, normalized in zip(raw_protocols, normalized_protocols)
        )
        rejected_protocols = [
            {
                "action": str(item.get("action", "")),
                "from_agent": str(item.get("from_agent", "")),
                "to_agent": str(item.get("to_agent", "")),
                "reason": self._protocol_rejection_reason(item, allowed_agent_ids),
            }
            for item, parsed in zip(normalized_protocols, protocols)
            if parsed is None
        ]
        self.last_diagnostics.update(
            {
                "accepted_protocol_update_count": sum(item is not None for item in protocols),
                "normalized_protocol_agent_ref_count": normalized_count,
                "normalized_protocol_evidence_count": normalized_evidence_count,
                "rejected_protocol_updates": rejected_protocols,
            }
        )
        template = self._template(payload.get("team_template_update"))
        return CollaborationReflection(
            protocol_updates=[item for item in protocols if item is not None],
            team_template_update=template,
        )

    def _normalize_protocol_payload(
        self,
        value: dict[str, Any],
        agents: list[Agent],
        observations: list[dict[str, Any]],
    ) -> dict[str, Any]:
        normalized = self._normalize_protocol_agent_refs(value, agents, observations)
        evidence = normalized.get("evidence", {})
        if isinstance(evidence, str):
            normalized["evidence"] = {"observation": evidence}
        elif isinstance(evidence, list):
            normalized["evidence"] = {"observations": evidence}
        return normalized

    def _normalize_protocol_agent_refs(
        self,
        value: dict[str, Any],
        agents: list[Agent],
        observations: list[dict[str, Any]],
    ) -> dict[str, Any]:
        normalized = dict(value)
        agent_by_id = {agent.id: agent for agent in agents}
        from_ref = str(value.get("from_agent", "")).strip()
        to_ref = str(value.get("to_agent", "")).strip()
        if from_ref in agent_by_id and to_ref in agent_by_id:
            return normalized

        def matches(reference: str, agent_id: str) -> bool:
            if reference == agent_id:
                return True
            agent = agent_by_id.get(agent_id)
            return bool(agent and agent.role.casefold() == reference.casefold())

        matching_edges = {
            (str(item.get("from_agent", "")), str(item.get("to_agent", "")))
            for item in observations
            if item.get("evolvable", True)
            and matches(from_ref, str(item.get("from_agent", "")))
            and matches(to_ref, str(item.get("to_agent", "")))
        }
        if len(matching_edges) == 1:
            normalized["from_agent"], normalized["to_agent"] = next(iter(matching_edges))
        return normalized

    def _protocol_rejection_reason(
        self, value: dict[str, Any], allowed_agent_ids: set[str]
    ) -> str:
        action = str(value.get("action", "no_update"))
        if action not in {"create", "refine", "retain", "no_update"}:
            return "invalid_action"
        if action == "no_update":
            return "not_rejected"
        from_agent = str(value.get("from_agent", ""))
        to_agent = str(value.get("to_agent", ""))
        if not from_agent or not to_agent:
            return "missing_agent_id"
        if from_agent == to_agent:
            return "self_edge"
        if from_agent not in allowed_agent_ids or to_agent not in allowed_agent_ids:
            return "unknown_agent_id"
        if not isinstance(value.get("proposed_patch", {}), dict):
            return "invalid_patch"
        if not isinstance(value.get("evidence", {}), dict):
            return "invalid_evidence"
        if action in {"create", "refine"} and not self._has_specific_protocol_instruction(
            value.get("proposed_patch", {})
        ):
            return "underspecified_patch"
        return "unknown_validation_error"

    def _protocol(
        self, value: dict[str, Any], allowed_agent_ids: set[str]
    ) -> ProtocolReflection | None:
        action = str(value.get("action", "no_update"))
        if action not in {"create", "refine", "retain", "no_update"}:
            return None
        from_agent, to_agent = str(value.get("from_agent", "")), str(value.get("to_agent", ""))
        if action != "no_update" and (not from_agent or not to_agent or from_agent == to_agent):
            return None
        if action != "no_update" and (
            from_agent not in allowed_agent_ids or to_agent not in allowed_agent_ids
        ):
            return None
        patch, evidence = value.get("proposed_patch", {}), value.get("evidence", {})
        if not isinstance(patch, dict) or not isinstance(evidence, dict):
            return None
        if action in {"create", "refine"} and not self._has_specific_protocol_instruction(patch):
            return None
        return ProtocolReflection(action, from_agent, to_agent, str(value.get("reason", "")).strip(), evidence, patch)

    def _has_specific_protocol_instruction(self, patch: dict[str, Any]) -> bool:
        instruction = str(patch.get("instruction", "")).strip()
        return len(instruction) >= 20 and len(instruction.split()) >= 3

    def _template(self, value: object) -> TeamTemplateReflection | None:
        if not isinstance(value, dict):
            return None
        action = str(value.get("action", "no_update"))
        if action not in {"create", "refine", "retain", "no_update"}:
            return None
        applicability = value.get("applicability", {})
        role_slots = value.get("role_slots", [])
        preferred = value.get("preferred_agents_by_role", {})
        capability_to_roles = value.get("capability_to_roles", {})
        evidence = value.get("evidence", {})
        if action != "no_update" and not isinstance(role_slots, list):
            return None
        if (
            not isinstance(applicability, dict)
            or not isinstance(role_slots, list)
            or not isinstance(preferred, dict)
            or not isinstance(capability_to_roles, dict)
            or not isinstance(evidence, dict)
        ):
            return None
        return TeamTemplateReflection(
            action=action,
            reason=str(value.get("reason", "")).strip(),
            applicability=applicability,
            role_slots=role_slots,
            preferred_agents_by_role=preferred,
            capability_to_roles={str(key): str(role) for key, role in capability_to_roles.items()},
            evidence=evidence,
        )
