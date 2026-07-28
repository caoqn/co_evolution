from __future__ import annotations

from collections import Counter
from hashlib import sha1
from math import log, sqrt
from typing import Any

from co_evolution.schemas import Agent, CollaborationMemory, TaskSpec


class RoleAssigner:
    """Select role assignments, optionally reusing a task-matched team template.

    Templates affect only assignment. Subtask dependencies and handoff protocols remain
    owned by the decomposer, planner, and protocol graph respectively.
    """

    CANDIDATE_PROBE_RATE = 0.20
    EXPLORATION_WEIGHT = 0.40
    ASSIGNMENT_FIT_WEIGHT = 0.10
    CANDIDATE_PROBE_BONUS = 0.02

    def __init__(self) -> None:
        self.last_metadata: dict[str, Any] = {}

    def assign(
        self,
        task_spec: TaskSpec,
        agents: list[Agent],
        collaboration_memory: CollaborationMemory | None = None,
        use_team_templates: bool = True,
    ) -> dict[str, str]:
        base_assignments = self._fallback_assign(task_spec, agents)
        candidates = self._candidate_assignments(
            task_spec,
            agents,
            collaboration_memory,
            base_assignments,
            use_team_templates,
        )
        best = max(candidates, key=lambda item: item["score"])
        assignments = dict(best["assignments"])
        self.last_metadata = {
            "used_template_prior": best.get("template_id") is not None,
            "team_templates_enabled": use_team_templates,
            "template_task_type": collaboration_memory.task_type if collaboration_memory else None,
            "selected_template_id": best.get("template_id"),
            "selected_template_cluster": best.get("task_cluster"),
            "selected_template_score": best["score"],
            "candidate_templates": [
                {
                    "template_id": item.get("template_id"),
                    "task_cluster": item.get("task_cluster"),
                    "description": item.get("description"),
                    "score": item["score"],
                    "roles": item.get("template_roles", []),
                    "valid_matches": len(item.get("template_assignments", [])),
                    "selection_features": item.get("selection_features", {}),
                }
                for item in candidates
            ],
            "template_assignments": best.get("template_assignments", []),
            "fallback_assignments": dict(base_assignments),
            "assignments": assignments,
        }
        return assignments

    def _fallback_assign(self, task_spec: TaskSpec, agents: list[Agent]) -> dict[str, str]:
        assignments: dict[str, str] = {}
        fallback = agents[0].id if agents else "unknown_agent"
        for subtask in task_spec.subtasks:
            matched = next((agent for agent in agents if agent.role == subtask.required_role), None)
            assignments[subtask.id] = matched.id if matched else fallback
        return assignments

    def _candidate_assignments(
        self,
        task_spec: TaskSpec,
        agents: list[Agent],
        collaboration_memory: CollaborationMemory | None,
        base_assignments: dict[str, str],
        use_team_templates: bool,
    ) -> list[dict[str, Any]]:
        fallback_outcomes = (
            collaboration_memory.metadata.get("fallback_outcomes", {})
            if collaboration_memory
            else {}
        )
        if not isinstance(fallback_outcomes, dict):
            fallback_outcomes = {}
        fallback_scores = self._valid_outcome_scores(fallback_outcomes)
        fallback_trials = len(fallback_scores)
        templates = self._team_templates(collaboration_memory) if collaboration_memory else []
        total_trials = fallback_trials + sum(self._template_trial_count(item) for item in templates)
        exploration_enabled = bool(task_spec.metadata.get("allow_template_candidates", True))
        fallback_history = self._smoothed_utility(fallback_scores, 0, fallback_trials)
        fallback_exploration = self._exploration_bonus(
            total_trials, fallback_trials, exploration_enabled, prior_trials=1
        )
        fallback_fit = self._assignment_fit(task_spec, agents, base_assignments)
        fallback_score = (
            fallback_history
            + self.EXPLORATION_WEIGHT * fallback_exploration
            + self.ASSIGNMENT_FIT_WEIGHT * fallback_fit
        )
        candidates = [
            {
                "template_id": None,
                "task_cluster": collaboration_memory.task_type if collaboration_memory else None,
                "description": "Role-matching fallback assignment",
                "template_roles": [],
                "assignments": dict(base_assignments),
                "template_assignments": [],
                "selection_features": {
                    "source": "fallback",
                    "history_trial_count": fallback_trials,
                    "smoothed_success_rate": fallback_history,
                    "exploration_enabled": exploration_enabled,
                    "exploration_bonus": fallback_exploration,
                    "assignment_fit": fallback_fit,
                },
                "score": fallback_score,
            }
        ]
        if not collaboration_memory or not use_team_templates:
            return candidates

        for template in templates:
            if template.get("status") not in {"active", "candidate"}:
                continue
            if (
                template.get("status") == "candidate"
                and not task_spec.metadata.get("allow_template_candidates", True)
            ):
                continue
            if template.get("status") == "candidate" and not self._should_probe_candidate_template(
                task_spec, template, collaboration_memory
            ):
                continue
            match = self._match_template(task_spec, collaboration_memory.task_type, template)
            if match is None:
                continue
            assignments, template_assignments = self._assign_from_template(
                task_spec, agents, base_assignments, template
            )
            if len(template_assignments) != len(task_spec.subtasks):
                continue
            preference_coverage = len(template_assignments) / max(len(task_spec.subtasks), 1)
            success_evidence = len(template.get("successful_task_ids", []))
            failure_evidence = len(template.get("failed_task_ids", []))
            outcome_scores = template.get("outcome_scores", {})
            valid_scores = self._valid_outcome_scores(outcome_scores)
            trials = self._template_trial_count(template)
            history_rate = self._smoothed_utility(
                valid_scores, success_evidence, trials
            )
            exploration_bonus = self._exploration_bonus(
                total_trials, trials, exploration_enabled
            )
            candidate_bonus = (
                self.CANDIDATE_PROBE_BONUS
                if template.get("status") == "candidate" and template.get("probe_ready")
                else 0.0
            )
            assignment_fit = self._assignment_fit(task_spec, agents, assignments)
            score = (
                history_rate
                + self.EXPLORATION_WEIGHT * exploration_bonus
                + self.ASSIGNMENT_FIT_WEIGHT * assignment_fit
                + candidate_bonus
            )
            candidates.append(
                {
                    "template_id": template.get("template_id") or template.get("key"),
                    "task_cluster": template.get("task_cluster") or collaboration_memory.task_type,
                    "description": template.get("description", ""),
                    "template_roles": [item["role"] for item in match["role_slots"]],
                    "assignments": assignments,
                    "template_assignments": template_assignments,
                    "selection_features": {
                        **match,
                        "capability_to_roles": self._capability_routing(template),
                        "preference_coverage": preference_coverage,
                        "successful_evidence_count": success_evidence,
                        "failed_evidence_count": failure_evidence,
                        "history_trial_count": trials,
                        "smoothed_success_rate": history_rate,
                        "performance_source": "task_scores" if valid_scores else "binary_outcomes",
                        "exploration_enabled": exploration_enabled,
                        "exploration_bonus": exploration_bonus,
                        "candidate_probe_bonus": candidate_bonus,
                        "assignment_fit": assignment_fit,
                    },
                    "score": score,
                }
            )
        return candidates

    def _should_probe_candidate_template(
        self,
        task_spec: TaskSpec,
        template: dict[str, Any],
        memory: CollaborationMemory,
    ) -> bool:
        parent_id = str(template.get("parent_template_id") or "")
        if not parent_id:
            return True
        parent_active = any(
            item.get("template_id") == parent_id and item.get("status") == "active"
            for item in self._team_templates(memory)
        )
        if not parent_active:
            return True
        payload = f"{task_spec.task_id}|{template.get('template_id', '')}"
        bucket = int(sha1(payload.encode("utf-8")).hexdigest()[:8], 16) / 0xFFFFFFFF
        return bucket < self.CANDIDATE_PROBE_RATE

    def _match_template(
        self,
        task_spec: TaskSpec,
        task_type: str,
        template: dict[str, Any],
    ) -> dict[str, Any] | None:
        role_slots = self._normalise_role_slots(template.get("role_slots", []))
        if not role_slots:
            return None
        applicability = self._normalise_applicability(template.get("applicability", {}), task_type)
        if applicability is None:
            return None
        if not self._matches_applicability(task_spec, task_type, applicability):
            return None
        role_score = self._role_composition_score(
            task_spec, role_slots, applicability["role_match"], self._capability_routing(template)
        )
        if role_score is None:
            return None
        return {
            "applicability": self._applicability_score(applicability),
            "role_composition": role_score,
            "role_match": applicability["role_match"],
            "role_slots": role_slots,
        }

    def _assign_from_template(
        self,
        task_spec: TaskSpec,
        agents: list[Agent],
        base_assignments: dict[str, str],
        template: dict[str, Any],
    ) -> tuple[dict[str, str], list[dict[str, Any]]]:
        assignments = dict(base_assignments)
        agent_by_id = {agent.id: agent for agent in agents}
        preferred = template.get("preferred_agents_by_role", {})
        if not isinstance(preferred, dict):
            return assignments, []
        role_offsets: dict[str, int] = {}
        routing = self._capability_routing(template)
        used: list[dict[str, Any]] = []
        for subtask in task_spec.subtasks:
            effective_role = self._effective_role(subtask.required_role, subtask.required_functions, routing)
            preferred_ids = [
                str(agent_id)
                for agent_id in preferred.get(effective_role, [])
                if agent_by_id.get(str(agent_id))
                and agent_by_id[str(agent_id)].role == effective_role
            ]
            if not preferred_ids:
                return assignments, []
            offset = role_offsets.get(effective_role, 0)
            ranked_ids = sorted(
                preferred_ids,
                key=lambda agent_id: self._agent_task_fit(
                    agent_by_id[agent_id], task_spec, subtask.required_functions
                ),
                reverse=True,
            )
            selected = ranked_ids[offset % len(ranked_ids)]
            role_offsets[effective_role] = offset + 1
            assignments[subtask.id] = selected
            used.append(
                {
                    "subtask_id": subtask.id,
                    "agent_id": selected,
                    "reason": "matched capability-routed team template",
                    "effective_role": effective_role,
                }
            )
        return assignments, used

    def _matches_applicability(
        self,
        task_spec: TaskSpec,
        task_type: str,
        applicability: dict[str, Any],
    ) -> bool:
        if task_type not in applicability["task_types"]:
            return False
        functions = {function for subtask in task_spec.subtasks for function in subtask.required_functions}
        if not set(applicability["required_functions_all"]).issubset(functions):
            return False
        task_text = f"{task_spec.raw_task} {' '.join(subtask.description for subtask in task_spec.subtasks)}".lower()
        keywords = applicability["keywords_any"]
        if keywords and not any(keyword.lower() in task_text for keyword in keywords):
            return False
        operation_types = applicability["operation_types"]
        operation_type = str(task_spec.metadata.get("operation_type", "general")).lower()
        if operation_types and operation_type not in operation_types:
            return False
        workflow_types = applicability["workflow_types"]
        workflow_type = str(task_spec.metadata.get("workflow_type", "general")).lower()
        if workflow_types and workflow_type not in workflow_types:
            return False
        return applicability["min_subtasks"] <= len(task_spec.subtasks) <= applicability["max_subtasks"]

    def _normalise_applicability(self, value: object, default_task_type: str) -> dict[str, Any] | None:
        if not isinstance(value, dict):
            # Legacy templates only apply to the memory bucket in which they were learned.
            value = {}
        task_types = self._strings(value.get("task_types", [default_task_type]))
        functions = self._strings(value.get("required_functions_all", []))
        keywords = self._strings(value.get("keywords_any", []))
        operation_types = [item.lower() for item in self._strings(value.get("operation_types", []))]
        workflow_types = [item.lower() for item in self._strings(value.get("workflow_types", []))]
        role_match = str(value.get("role_match", "exact")).lower()
        try:
            min_subtasks = int(value.get("min_subtasks", 1))
            max_subtasks = int(value.get("max_subtasks", 99))
        except (TypeError, ValueError):
            return None
        if not task_types or role_match not in {"exact", "at_least"} or min_subtasks < 1 or max_subtasks < min_subtasks:
            return None
        return {
            "task_types": task_types,
            "required_functions_all": functions,
            "keywords_any": keywords,
            "operation_types": operation_types,
            "workflow_types": workflow_types,
            "min_subtasks": min_subtasks,
            "max_subtasks": max_subtasks,
            "role_match": role_match,
        }

    def _normalise_role_slots(self, value: object) -> list[dict[str, Any]]:
        if not isinstance(value, list):
            return []
        counts: Counter[str] = Counter()
        for item in value:
            if not isinstance(item, dict):
                return []
            role = str(item.get("role", "")).strip()
            try:
                count = int(item.get("count", 0))
            except (TypeError, ValueError):
                return []
            if not role or count < 1:
                return []
            counts[role] += count
        return [{"role": role, "count": count} for role, count in sorted(counts.items())]

    def _role_composition_score(
        self,
        task_spec: TaskSpec,
        role_slots: list[dict[str, Any]],
        match_mode: str,
        capability_to_roles: dict[str, str] | None = None,
    ) -> float | None:
        required = Counter(
            self._effective_role(subtask.required_role, subtask.required_functions, capability_to_roles or {})
            for subtask in task_spec.subtasks
        )
        expected = Counter({item["role"]: item["count"] for item in role_slots})
        if match_mode == "exact":
            return 1.0 if required == expected else None
        if any(required[role] < count for role, count in expected.items()):
            return None
        return sum(expected.values()) / max(sum(required.values()), 1)

    def _applicability_score(self, applicability: dict[str, Any]) -> float:
        explicit_conditions = sum(
            bool(applicability[key])
            for key in ("required_functions_all", "keywords_any", "operation_types", "workflow_types")
        )
        size_condition = int(
            applicability["min_subtasks"] != 1 or applicability["max_subtasks"] != 99
        )
        return 1.0 + (0.25 * (explicit_conditions + size_condition))

    def _team_templates(self, collaboration_memory: CollaborationMemory) -> list[dict[str, Any]]:
        templates = collaboration_memory.metadata.get("team_templates", [])
        return [dict(item) for item in templates if isinstance(item, dict)] if isinstance(templates, list) else []

    def _capability_routing(self, template: dict[str, Any]) -> dict[str, str]:
        raw = template.get("capability_to_roles", {})
        if not isinstance(raw, dict):
            return {}
        return {
            str(capability).strip(): str(role).strip()
            for capability, role in raw.items()
            if str(capability).strip() and str(role).strip()
        }

    def _effective_role(
        self, fallback_role: str, required_functions: list[str], capability_to_roles: dict[str, str]
    ) -> str:
        routed = {capability_to_roles[function] for function in required_functions if function in capability_to_roles}
        return next(iter(routed)) if len(routed) == 1 else fallback_role

    def _agent_task_fit(
        self, agent: Agent, task_spec: TaskSpec, required_functions: list[str]
    ) -> tuple[int, int, str]:
        capabilities = {item.lower() for item in agent.capabilities}
        operation = str(task_spec.metadata.get("operation_type", "general")).lower()
        workflow = str(task_spec.metadata.get("workflow_type", "general")).lower()
        desired = {item.lower() for item in required_functions}
        if operation == "query":
            desired.update({"query_execution", "completion_evidence", "api_documentation"})
        elif operation == "mutation":
            desired.update({"state_mutation", "failure_diagnosis", "entity_tracking"})
        if workflow == "cross_app_transfer":
            desired.update({"cross_app_planning", "cross_app_navigation", "cross_app_verification"})
        if workflow == "batch_aggregation":
            desired.update({"batch_execution", "aggregation", "pagination"})
        return (len(capabilities & desired), len(capabilities), agent.id)

    def _template_trial_count(self, template: dict[str, Any]) -> int:
        scores = template.get("outcome_scores", {})
        if isinstance(scores, dict) and scores:
            return len(scores)
        return len(template.get("successful_task_ids", [])) + len(template.get("failed_task_ids", []))

    def _valid_outcome_scores(self, scores: object) -> list[float]:
        if not isinstance(scores, dict):
            return []
        return [
            max(0.0, min(1.0, float(value)))
            for value in scores.values()
            if isinstance(value, (int, float))
        ]

    def _smoothed_utility(
        self,
        scores: list[float],
        success_evidence: int,
        trials: int,
    ) -> float:
        if scores:
            return (sum(scores) + 1.0) / (len(scores) + 2.0)
        return (success_evidence + 1.0) / (trials + 2.0)

    def _exploration_bonus(
        self,
        total_trials: int,
        trials: int,
        enabled: bool,
        *,
        prior_trials: int = 0,
    ) -> float:
        if not enabled:
            return 0.0
        return sqrt(log(total_trials + 2.0) / (trials + prior_trials + 1.0))

    def _assignment_fit(
        self,
        task_spec: TaskSpec,
        agents: list[Agent],
        assignments: dict[str, str],
    ) -> float:
        if not task_spec.subtasks:
            return 0.0
        agent_by_id = {agent.id: agent for agent in agents}
        scores: list[float] = []
        for subtask in task_spec.subtasks:
            agent = agent_by_id.get(assignments.get(subtask.id, ""))
            if agent is None:
                scores.append(0.0)
                continue
            role_fit = 0.7 if agent.role == subtask.required_role else 0.0
            required = {item.lower() for item in subtask.required_functions}
            capabilities = {item.lower() for item in agent.capabilities}
            capability_fit = len(required & capabilities) / len(required) if required else 1.0
            scores.append(role_fit + 0.3 * capability_fit)
        return sum(scores) / len(scores)

    def _strings(self, value: object) -> list[str]:
        if not isinstance(value, list):
            return []
        return sorted({str(item).strip() for item in value if str(item).strip()})
