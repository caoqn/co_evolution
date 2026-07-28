from __future__ import annotations

from hashlib import sha1
import re
from typing import Any

from co_evolution.schemas import Agent, CollaborationMemory, Evaluation, Plan, TaskSpec, Trajectory
from .collaboration_reflection import CollaborationReflection, ProtocolReflection, TeamTemplateReflection
from .outcome_attribution import assess_evolution_outcome


class CollaborationUpdater:
    """Apply explicit collaboration reflections to protocol and template memories."""

    MIN_VALIDATION_EVIDENCE = 2
    SUCCESS_THRESHOLD = 0.65

    def __init__(self) -> None:
        self.memories: dict[str, CollaborationMemory] = {}

    def update(
        self,
        task_type: str,
        plan: Plan,
        trajectory: Trajectory,
        evaluation: Evaluation,
        agents: list[Agent] | None = None,
        reflection: CollaborationReflection | None = None,
        task_spec: TaskSpec | None = None,
    ) -> CollaborationMemory:
        memory = self.memories.get(task_type, CollaborationMemory(task_type=task_type))
        outcome = assess_evolution_outcome(trajectory, evaluation)
        succeeded = (
            outcome["task_succeeded"]
            if outcome["collaboration_learning_eligible"] and evaluation.feedback_available
            else None
        )
        protocols = self._protocol_graph(memory)
        templates = self._team_templates(memory)
        reflection = reflection or CollaborationReflection()
        if not outcome["collaboration_learning_eligible"]:
            reflection = CollaborationReflection()
        self._validate_candidate_protocols(protocols, trajectory, succeeded)
        self._record_selected_template_outcome(
            memory,
            templates,
            plan,
            trajectory.task_id,
            succeeded,
            evaluation.task_score,
            outcome,
        )
        for proposal in reflection.protocol_updates:
            self._apply_protocol_reflection(
                protocols,
                proposal,
                trajectory.task_id,
                task_type,
                task_spec,
            )
        if reflection.team_template_update:
            self._apply_template_reflection(
                templates, task_type, reflection.team_template_update, trajectory.task_id, agents or []
            )
        memory.metadata["protocol_graph"] = protocols
        memory.metadata["team_templates"] = templates
        memory.metadata["last_collaboration_reflection"] = {
            "protocol_update_count": len(reflection.protocol_updates),
            "has_team_template_update": reflection.team_template_update is not None,
        }
        memory.metadata["last_outcome_attribution"] = dict(outcome)
        active_template = self._best_active_template(templates)
        memory.metadata["last_active_template_id"] = active_template.get("template_id")
        self.memories[task_type] = memory
        return memory

    def _apply_protocol_reflection(
        self,
        graph: dict[str, dict[str, Any]],
        proposal: ProtocolReflection,
        task_id: str,
        task_type: str = "general",
        task_spec: TaskSpec | None = None,
    ) -> None:
        if proposal.action in {"no_update", "retain"}:
            return
        instruction = str(
            proposal.proposed_patch.get("instruction")
            or self._default_instruction(proposal.from_agent, proposal.to_agent)
        )
        applicability = self._normalise_protocol_applicability(
            proposal.proposed_patch.get("applicability"), task_type, task_spec
        )
        active = next(
            (
                item
                for item in graph.values()
                if item.get("status") == "active"
                and item.get("from_agent") == proposal.from_agent
                and item.get("to_agent") == proposal.to_agent
                and self._compatible_protocol_scope(item.get("applicability"), applicability)
            ),
            None,
        )
        parent_id = str(active.get("protocol_id")) if active else None
        candidate_id = self._candidate_protocol_id(
            parent_id,
            proposal.from_agent,
            proposal.to_agent,
            instruction,
            applicability,
        )
        protocol = graph.get(candidate_id)
        if not isinstance(protocol, dict):
            protocol = {
                "protocol_id": candidate_id,
                "from_agent": proposal.from_agent,
                "to_agent": proposal.to_agent,
                "instruction": instruction,
                "payload_schema": proposal.proposed_patch.get("payload_schema")
                or (active or {}).get("payload_schema")
                or self._default_payload_schema(),
                "applicability": applicability,
                "status": "candidate",
                "parent_protocol_id": parent_id,
                "evidence_task_ids": [],
                "successful_task_ids": [],
                "locally_valid_task_ids": [],
                "task_supported_ids": [],
                "failed_task_ids": [],
                "version": int((active or {}).get("version", 0) or 0) + 1,
                "version_history": [],
                "probe_ready": True,
                "trial_task_ids_by_family": {},
            }
            graph[candidate_id] = protocol
        protocol["last_reflection_reason"] = proposal.reason
        protocol["last_reflection_evidence"] = proposal.evidence
        self._append_unique(protocol["evidence_task_ids"], task_id)
        protocol["pending_validation"] = True

    def _apply_template_reflection(
        self,
        templates: list[dict[str, Any]],
        task_type: str,
        proposal: TeamTemplateReflection,
        task_id: str,
        agents: list[Agent],
    ) -> None:
        if proposal.action in {"no_update", "retain"}:
            return
        role_slots = self._normalise_role_slots(proposal.role_slots)
        if not role_slots:
            return
        capability_to_roles = self._normalise_capability_to_roles(
            proposal.capability_to_roles, role_slots
        )
        preferred_agents = self._valid_preferred_agents(
            proposal.preferred_agents_by_role, agents
        )
        if not self._has_sufficient_preferences(role_slots, preferred_agents):
            return
        applicability = self._normalise_applicability(proposal.applicability, task_type)
        if not applicability:
            return
        key = self._team_template_key(
            applicability, role_slots, preferred_agents, capability_to_roles
        )
        active = next(
            (item for item in templates if item.get("key") == key and item.get("status") == "active"),
            None,
        )
        parent_id = str(active.get("template_id")) if active else None
        candidate_id = self._candidate_template_id(
            parent_id, task_type, key, preferred_agents
        )
        template = next(
            (item for item in templates if item.get("template_id") == candidate_id), None
        )
        if template is None:
            cluster = self._task_cluster(task_type)
            template = {
                "template_id": candidate_id,
                "key": key,
                "task_cluster": cluster,
                "description": f"Team assignment template for {cluster.replace('_', ' ')} tasks",
                "applicability": applicability,
                "role_slots": role_slots,
                "preferred_agents_by_role": preferred_agents,
                "capability_to_roles": capability_to_roles,
                "status": "candidate",
                "parent_template_id": parent_id,
                "evidence_task_ids": [],
                "successful_task_ids": [],
                "failed_task_ids": [],
                "version": int((active or {}).get("version", 0) or 0) + 1,
                "version_history": [],
                "probe_ready": True,
            }
            templates.append(template)
        template["last_reflection_reason"] = proposal.reason
        template["last_reflection_evidence"] = proposal.evidence
        self._append_unique(template["evidence_task_ids"], task_id)
        template["pending_validation"] = True
        templates.sort(key=self._template_sort_key, reverse=True)

    def _validate_candidate_protocols(
        self,
        graph: dict[str, dict[str, Any]],
        trajectory: Trajectory,
        succeeded: bool | None,
    ) -> None:
        if succeeded is None:
            return
        for event in trajectory.protocol_events:
            protocol_id = str(event.get("protocol_id") or "")
            protocol = graph.get(protocol_id)
            if not isinstance(protocol, dict) or protocol.get("status") != "candidate":
                continue
            handoff_valid = bool(event.get("handoff_valid", True))
            family = str(event.get("trial_task_family") or "").strip()
            if family:
                trials = protocol.setdefault("trial_task_ids_by_family", {}).setdefault(family, [])
                self._append_unique(trials, trajectory.task_id)
            locally_usable = (
                bool(event.get("received", True))
                and bool(event.get("context_injected", True))
                and bool(event.get("receiver_output_present", True))
                and not bool(event.get("rework_required", False))
                and str(event.get("receiver_status", "produced_output"))
                not in {"empty", "blocked", "failed", "produced_with_errors"}
            )
            self._record_protocol_validation(
                protocol,
                trajectory.task_id,
                handoff_valid,
                locally_usable,
                succeeded,
            )
            protocol["last_handoff_validation"] = {
                "task_id": trajectory.task_id,
                "valid": handoff_valid,
                "locally_usable": locally_usable,
                "receiver_status": event.get("receiver_status", "unknown"),
                "rework_required": bool(event.get("rework_required", False)),
                "missing_fields": list(event.get("missing_fields", [])),
            }
            if protocol.get("status") == "active":
                self._deprecate_parent(
                    graph,
                    str(protocol.get("parent_protocol_id") or ""),
                    protocol_id,
                )

    def _record_protocol_validation(
        self,
        protocol: dict[str, Any],
        task_id: str,
        handoff_valid: bool,
        locally_usable: bool,
        task_succeeded: bool,
    ) -> None:
        self._append_unique(protocol.setdefault("evidence_task_ids", []), task_id)
        protocol["pending_validation"] = False
        if not handoff_valid:
            self._append_unique(protocol.setdefault("failed_task_ids", []), task_id)
            protocol["status"] = "rejected"
            return

        if not locally_usable:
            self._append_unique(protocol.setdefault("inconclusive_task_ids", []), task_id)
            protocol["pending_validation"] = True
            return

        self._append_unique(protocol.setdefault("locally_valid_task_ids", []), task_id)
        # Retain this legacy field for bank readers that treat it as positive protocol evidence.
        self._append_unique(protocol.setdefault("successful_task_ids", []), task_id)
        if task_succeeded:
            self._append_unique(protocol.setdefault("task_supported_ids", []), task_id)
        if (
            len(protocol["locally_valid_task_ids"]) >= self.MIN_VALIDATION_EVIDENCE
            and protocol["task_supported_ids"]
            and not protocol.get("failed_task_ids", [])
        ):
            protocol["status"] = "active"

    def _record_selected_template_outcome(
        self,
        memory: CollaborationMemory,
        templates: list[dict[str, Any]],
        plan: Plan,
        task_id: str,
        succeeded: bool | None,
        task_score: float,
        outcome: dict[str, Any],
    ) -> None:
        if succeeded is None:
            return
        assignment = plan.metadata.get("assignment_metadata", {})
        template_id = assignment.get("selected_template_id") if isinstance(assignment, dict) else None
        if template_id is None:
            fallback_outcomes = memory.metadata.setdefault("fallback_outcomes", {})
            if isinstance(fallback_outcomes, dict):
                fallback_outcomes[task_id] = max(0.0, min(1.0, float(task_score)))
            memory.metadata["last_assignment_attribution"] = {
                "task_id": task_id,
                "source": "fallback",
                "rollout_valid": bool(outcome.get("rollout_valid")),
                "failure_category": outcome.get("category"),
            }
            return
        template = next(
            (item for item in templates if item.get("template_id") == template_id),
            None,
        )
        if not template:
            return
        assignments = assignment.get("assignments", {}) if isinstance(assignment, dict) else {}
        fallback = assignment.get("fallback_assignments", {}) if isinstance(assignment, dict) else {}
        if not isinstance(assignments, dict) or not isinstance(fallback, dict) or not fallback:
            # Legacy plans persisted only selected_template_id. Their executed plan
            # steps are the strongest available evidence that the selected template
            # was exposed; new plans always use the exact assignment comparison.
            exposure_count = len({step.subtask_id for step in plan.steps})
            exposure = 1.0 if exposure_count else 0.0
            exposure_source = "legacy_plan_selection"
        else:
            comparable = set(assignments) & set(fallback)
            exposure_count = sum(assignments[key] != fallback[key] for key in comparable)
            exposure = exposure_count / max(len(comparable), 1)
            exposure_source = "assignment_delta"
        attribution = {
            "task_id": task_id,
            "source": "template",
            "template_id": template_id,
            "rollout_valid": bool(outcome.get("rollout_valid")),
            "failure_category": outcome.get("category"),
            "exposure_count": exposure_count,
            "exposure": exposure,
            "exposure_source": exposure_source,
        }
        memory.metadata["last_assignment_attribution"] = attribution
        template["last_attribution"] = attribution
        if exposure_count == 0:
            self._append_unique(template.setdefault("inconclusive_task_ids", []), task_id)
            return
        template.setdefault("outcome_scores", {})[task_id] = max(
            0.0, min(1.0, float(task_score))
        )
        prior_status = template.get("status")
        if prior_status == "candidate":
            self._record_candidate_validation(template, task_id, succeeded)
        elif prior_status == "active":
            self._append_unique(template.setdefault("evidence_task_ids", []), task_id)
            self._append_unique(
                template.setdefault(
                    "successful_task_ids" if succeeded else "failed_task_ids", []
                ),
                task_id,
            )
            template["last_outcome"] = {"task_id": task_id, "succeeded": succeeded}
        if prior_status == "candidate" and template.get("status") == "active":
            self._deprecate_parent_list(
                templates,
                str(template.get("parent_template_id") or ""),
                str(template_id),
            )

    def _record_candidate_validation(
        self, asset: dict[str, Any], task_id: str, succeeded: bool
    ) -> None:
        self._append_unique(asset.setdefault("evidence_task_ids", []), task_id)
        target = asset.setdefault(
            "successful_task_ids" if succeeded else "failed_task_ids", []
        )
        self._append_unique(target, task_id)
        asset["pending_validation"] = False
        if not succeeded:
            asset["status"] = "rejected"
        elif self._is_validated(asset):
            asset["status"] = "active"

    def _deprecate_parent(
        self, graph: dict[str, dict[str, Any]], parent_id: str, replacement_id: str
    ) -> None:
        parent = graph.get(parent_id)
        if isinstance(parent, dict) and parent.get("status") == "active":
            parent["status"] = "deprecated"
            parent["replaced_by"] = replacement_id

    def _deprecate_parent_list(
        self, assets: list[dict[str, Any]], parent_id: str, replacement_id: str
    ) -> None:
        parent = next((item for item in assets if item.get("template_id") == parent_id), None)
        if isinstance(parent, dict) and parent.get("status") == "active":
            parent["status"] = "deprecated"
            parent["replaced_by"] = replacement_id

    # Kept for reading legacy banks; new updates must originate in a collaboration reflection.
    def _record_protocol_evidence(
        self,
        graph: dict[str, dict[str, Any]],
        event: dict[str, Any],
        task_id: str,
        succeeded: bool,
    ) -> str:
        """Deprecated compatibility helper for external callers."""
        from_agent = str(event.get("from_agent", ""))
        to_agent = str(event.get("to_agent", ""))
        if not from_agent or not to_agent:
            return ""
        self._apply_protocol_reflection(
            graph,
            ProtocolReflection("retain", from_agent, to_agent, "legacy evidence", {}, {"instruction": event.get("instruction", "")}),
            task_id,
        )
        return next((key for key, value in graph.items() if value.get("from_agent") == from_agent and value.get("to_agent") == to_agent), "")

    def _protocol_graph(self, memory: CollaborationMemory) -> dict[str, dict[str, Any]]:
        raw = memory.metadata.get("protocol_graph", {})
        if isinstance(raw, dict):
            return {str(key): dict(value) for key, value in raw.items() if isinstance(value, dict)}
        return {}

    def _team_templates(self, memory: CollaborationMemory) -> list[dict[str, Any]]:
        raw = memory.metadata.get("team_templates", [])
        if isinstance(raw, list):
            return [dict(value) for value in raw if isinstance(value, dict)]
        return []

    def _best_active_template(self, templates: list[dict[str, Any]]) -> dict[str, Any]:
        active = [item for item in templates if item.get("status") == "active"]
        return max(active, key=self._template_sort_key) if active else {}

    def _is_validated(self, asset: dict[str, Any]) -> bool:
        return (
            len(asset.get("successful_task_ids", [])) >= self.MIN_VALIDATION_EVIDENCE
            and not asset.get("failed_task_ids", [])
        )

    def _template_sort_key(self, template: dict[str, Any]) -> tuple[int, int, int]:
        return (
            1 if template.get("status") == "active" else 0,
            len(template.get("successful_task_ids", [])),
            -len(template.get("failed_task_ids", [])),
        )

    def _default_payload_schema(self) -> dict[str, Any]:
        return {"required_fields": ["artifact", "summary", "open_questions"]}

    def _default_instruction(self, from_agent: str, to_agent: str) -> str:
        return f"{from_agent} must hand {to_agent} an explicit artifact summary and unresolved questions."

    def _protocol_id(self, from_agent: str, to_agent: str, instruction: str) -> str:
        digest = sha1(instruction.encode("utf-8")).hexdigest()[:8]
        return f"proto_{from_agent}_to_{to_agent}_{digest}"

    def _candidate_protocol_id(
        self,
        parent_id: str | None,
        from_agent: str,
        to_agent: str,
        instruction: str,
        applicability: dict[str, Any] | None = None,
    ) -> str:
        base = parent_id or f"{from_agent}_to_{to_agent}"
        payload = f"{instruction}|{repr(sorted((applicability or {}).items()))}"
        digest = sha1(payload.encode("utf-8")).hexdigest()[:8]
        return f"{base}_candidate_{digest}"

    def _normalise_protocol_applicability(
        self,
        value: object,
        task_type: str,
        task_spec: TaskSpec | None,
    ) -> dict[str, Any]:
        raw = dict(value) if isinstance(value, dict) else {}
        metadata = task_spec.metadata if task_spec else {}
        task_types = self._normalise_strings(raw.get("task_types", [task_type])) or [task_type]
        apps_all = self._normalise_strings(
            raw.get("apps_all", metadata.get("relevant_apps", []))
        )
        apps_any = self._normalise_strings(raw.get("apps_any", []))
        required_all = self._normalise_strings(raw.get("required_functions_all", []))
        required_any = self._normalise_strings(raw.get("required_functions_any", []))
        operation_types = self._normalise_strings(
            raw.get(
                "operation_types",
                [metadata.get("operation_type")] if metadata.get("operation_type") else [],
            )
        )
        keywords = self._normalise_strings(raw.get("keywords_any", []))
        return {
            "task_types": task_types,
            "apps_all": apps_all,
            "apps_any": apps_any,
            "required_functions_all": required_all,
            "required_functions_any": required_any,
            "operation_types": operation_types,
            "keywords_any": keywords,
            "generality": str(raw.get("generality", "task_family")).strip() or "task_family",
        }

    def _compatible_protocol_scope(
        self, existing: object, proposed: dict[str, Any]
    ) -> bool:
        if not isinstance(existing, dict) or not existing:
            return True
        scope_fields = (
            "task_types",
            "apps_all",
            "apps_any",
            "required_functions_all",
            "required_functions_any",
            "operation_types",
        )
        return all(
            self._normalise_strings(existing.get(field, []))
            == self._normalise_strings(proposed.get(field, []))
            for field in scope_fields
        )

    def _template_id(self, cluster: str, key: str) -> str:
        return f"tpl_{cluster}_{sha1(key.encode('utf-8')).hexdigest()[:8]}"

    def _candidate_template_id(
        self,
        parent_id: str | None,
        task_type: str,
        key: str,
        preferred_agents: dict[str, list[str]],
    ) -> str:
        cluster = self._task_cluster(task_type)
        payload = f"{parent_id or key}|{sorted(preferred_agents.items())}"
        return f"tpl_{cluster}_{sha1(payload.encode('utf-8')).hexdigest()[:8]}_candidate"

    def _role_slots(self, roles: list[str]) -> list[dict[str, Any]]:
        counts: dict[str, int] = {}
        for role in roles:
            counts[role] = counts.get(role, 0) + 1
        return [{"role": role, "count": count} for role, count in sorted(counts.items())]

    def _normalise_role_slots(self, values: list[dict[str, Any]]) -> list[dict[str, Any]]:
        counts: dict[str, int] = {}
        for value in values:
            if not isinstance(value, dict):
                continue
            role = str(value.get("role", "")).strip()
            try:
                count = int(value.get("count", 0))
            except (TypeError, ValueError):
                count = 0
            if role and count > 0:
                counts[role] = counts.get(role, 0) + count
        return [{"role": role, "count": count} for role, count in sorted(counts.items())]

    def _valid_preferred_agents(self, values: object, agents: list[Agent]) -> dict[str, list[str]]:
        if not isinstance(values, dict):
            return {}
        agent_by_id = {agent.id: agent for agent in agents}
        normalized: dict[str, list[str]] = {}
        for role, preferred in values.items():
            role_name = str(role)
            if not isinstance(preferred, list):
                continue
            valid: list[str] = []
            for agent_id in preferred:
                normalized_id = str(agent_id)
                if (
                    normalized_id in agent_by_id
                    and agent_by_id[normalized_id].role == role_name
                    and normalized_id not in valid
                ):
                    valid.append(normalized_id)
            normalized[role_name] = valid
        return normalized

    def _has_sufficient_preferences(
        self,
        role_slots: list[dict[str, Any]],
        preferred_agents: dict[str, list[str]],
    ) -> bool:
        return all(len(preferred_agents.get(item["role"], [])) >= item["count"] for item in role_slots)

    def _normalise_capability_to_roles(
        self, values: object, role_slots: list[dict[str, Any]]
    ) -> dict[str, str]:
        if not isinstance(values, dict):
            return {}
        allowed_roles = {item["role"] for item in role_slots}
        return {
            str(capability).strip(): str(role).strip()
            for capability, role in values.items()
            if str(capability).strip() and str(role).strip() in allowed_roles
        }

    def _normalise_applicability(self, value: object, task_type: str) -> dict[str, Any]:
        if not isinstance(value, dict):
            value = {}
        task_types = self._normalise_strings(value.get("task_types", [task_type]))
        functions = self._normalise_strings(value.get("required_functions_all", []))
        keywords = self._normalise_strings(value.get("keywords_any", []))
        operation_types = self._normalise_strings(value.get("operation_types", []))
        role_match = str(value.get("role_match", "exact")).strip().lower()
        try:
            min_subtasks = int(value.get("min_subtasks", 1))
            max_subtasks = int(value.get("max_subtasks", 99))
        except (TypeError, ValueError):
            return {}
        if not task_types or role_match not in {"exact", "at_least"} or min_subtasks < 1 or max_subtasks < min_subtasks:
            return {}
        normalized = {
            "task_types": task_types,
            "required_functions_all": functions,
            "keywords_any": keywords,
            "min_subtasks": min_subtasks,
            "max_subtasks": max_subtasks,
            "role_match": role_match,
        }
        if operation_types:
            normalized["operation_types"] = operation_types
        return normalized

    def _team_template_key(
        self,
        applicability: dict[str, Any],
        role_slots: list[dict[str, Any]],
        preferred_agents: dict[str, list[str]],
        capability_to_roles: dict[str, str] | None = None,
    ) -> str:
        applicability_key = repr(sorted(applicability.items()))
        role_key = self._composition_key(role_slots)
        preference_key = repr(
            sorted((role, sorted(agent_ids)) for role, agent_ids in preferred_agents.items())
        )
        routing_key = repr(sorted((capability_to_roles or {}).items()))
        return f"{applicability_key}#{role_key}#{preference_key}#{routing_key}"

    def _normalise_strings(self, value: object) -> list[str]:
        if not isinstance(value, list):
            return []
        return sorted({str(item).strip() for item in value if str(item).strip()})

    def _composition_key(self, role_slots: list[dict[str, Any]]) -> str:
        return "|".join(f"{item['role']}:{item['count']}" for item in role_slots)

    def _preferred_agents(self, agent_ids: list[str], role_by_id: dict[str, str]) -> dict[str, list[str]]:
        preferred: dict[str, list[str]] = {}
        for agent_id in agent_ids:
            role = role_by_id.get(agent_id)
            if role:
                preferred.setdefault(role, [])
                if agent_id not in preferred[role]:
                    preferred[role].append(agent_id)
        return preferred

    def _merge_preferred_agents(self, current: object, observed: dict[str, list[str]]) -> dict[str, list[str]]:
        merged = {str(role): list(ids) for role, ids in current.items()} if isinstance(current, dict) else {}
        for role, agent_ids in observed.items():
            merged.setdefault(role, [])
            for agent_id in agent_ids:
                if agent_id not in merged[role]:
                    merged[role].append(agent_id)
        return merged

    def _task_cluster(self, task_type: str) -> str:
        normalized = re.sub(r"[^a-z0-9]+", "_", task_type.lower()).strip("_")
        return normalized or "general"

    def _append_unique(self, values: list[str], value: str) -> None:
        if value not in values:
            values.append(value)
    
