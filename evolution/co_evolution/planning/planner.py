from __future__ import annotations

import json
from hashlib import sha1
from typing import Any

from co_evolution.llm.client import LLMClient, chat_for_json
from co_evolution.schemas import Agent, CollaborationMemory, Plan, PlanStep, Subtask, TaskSpec
from co_evolution.skills.retriever import SkillRetriever


class DAGPlanner:
    """Compile explicit subtask dependencies into a topologically ordered agent-skill DAG."""

    CANDIDATE_PROBE_RATE = 0.20
    MAX_CANDIDATE_TRIALS_PER_FAMILY = 3
    SKILL_CANDIDATE_PROBE_RATE = 0.25
    MAX_SKILL_CANDIDATE_TRIALS = 3

    def build(
        self,
        task_spec: TaskSpec,
        assignments: dict[str, str],
        agents: list[Agent],
        retriever: SkillRetriever,
        collaboration_memory: CollaborationMemory | None = None,
        skill_overrides: dict[str, str | None] | None = None,
        allow_protocol_candidates: bool = True,
    ) -> Plan:
        agent_by_id = {agent.id: agent for agent in agents}
        ordered_subtasks, layers = self._topological_order(task_spec.subtasks)
        output_by_subtask = {subtask.id: f"artifact_{subtask.id}" for subtask in task_spec.subtasks}
        agent_by_subtask = {subtask.id: assignments[subtask.id] for subtask in task_spec.subtasks}
        steps: list[PlanStep] = []

        for index, subtask in enumerate(ordered_subtasks, start=1):
            agent = agent_by_id[assignments[subtask.id]]
            override_skill_id = (skill_overrides or {}).get(subtask.id, "__not_provided__")
            base_skill = (
                self._find_available_skill(override_skill_id, agent, subtask, retriever)
                if override_skill_id != "__not_provided__"
                else retriever.select(agent, subtask)
            )
            skill, skill_selection_mode = self._select_skill_candidate_probe(
                task_spec, agent, subtask, retriever, base_skill
            )
            dependency_outputs = [output_by_subtask[dependency] for dependency in subtask.dependencies]
            protocols = self._incoming_protocols(
                task_spec,
                subtask,
                agent.id,
                agent_by_subtask,
                {agent.id: agent.role for agent in agents},
                output_by_subtask,
                collaboration_memory,
                allow_protocol_candidates,
            )
            primary = protocols[0] if len(protocols) == 1 else {}
            steps.append(
                PlanStep(
                    step=index,
                    subtask_id=subtask.id,
                    agent_id=agent.id,
                    skill_id=skill.id if skill else None,
                    input_ref=dependency_outputs[0] if len(dependency_outputs) == 1 else None,
                    output_name=output_by_subtask[subtask.id],
                    dependency=dependency_outputs,
                    protocol_id=primary.get("protocol_id") if primary else None,
                    handoff_instruction=str(primary.get("instruction", "")) if primary else "",
                    handoff_payload_schema=dict(primary.get("payload_schema", {})) if primary else {},
                    handoff_protocols=protocols,
                    metadata={
                        "protocol_status": primary.get("status") if primary else None,
                        "dependency_subtasks": list(subtask.dependencies),
                        "skill_selection_mode": skill_selection_mode,
                        "candidate_skill_probe": skill.id if skill_selection_mode == "candidate_probe" else None,
                    },
                )
            )

        return Plan(
            task_id=task_spec.task_id,
            steps=steps,
            metadata={
                "plan_type": "dag",
                "plan_order_source": "subtask_dependencies",
                "execution_layers": layers,
                "protocol_ids": [
                    protocol["protocol_id"]
                    for step in steps
                    for protocol in step.handoff_protocols
                    if protocol.get("protocol_id")
                ],
                "skill_candidate_probe_ids": [
                    step.skill_id
                    for step in steps
                    if step.metadata.get("skill_selection_mode") == "candidate_probe"
                    and step.skill_id
                ],
            },
        )

    def _find_available_skill(
        self,
        skill_id: str | None,
        agent: Agent,
        subtask: Subtask,
        retriever: SkillRetriever,
    ):
        if skill_id is None:
            return None
        return next((skill for skill in retriever.candidates(agent, subtask) if skill.id == skill_id), None)

    def _select_skill_candidate_probe(
        self,
        task_spec: TaskSpec,
        agent: Agent,
        subtask: Subtask,
        retriever: SkillRetriever,
        base_skill,
    ):
        if not task_spec.metadata.get("allow_skill_candidates", False):
            return base_skill, "active_retrieval" if base_skill else "no_skill"
        pending = retriever.pending_candidates(agent, subtask, limit=3)
        eligible = [
            skill
            for skill in pending
            if len(set(skill.metadata.get("probe_task_ids", [])))
            < self.MAX_SKILL_CANDIDATE_TRIALS
        ]
        if not eligible:
            return base_skill, "active_retrieval" if base_skill else "no_skill"
        candidate = eligible[0]
        payload = f"{task_spec.task_id}|{subtask.id}|{candidate.id}"
        bucket = int(sha1(payload.encode("utf-8")).hexdigest()[:8], 16) / 0xFFFFFFFF
        if bucket >= self.SKILL_CANDIDATE_PROBE_RATE:
            return base_skill, "active_retrieval" if base_skill else "no_skill"
        return candidate, "candidate_probe"

    def _topological_order(self, subtasks: list[Subtask]) -> tuple[list[Subtask], list[list[str]]]:
        by_id = {subtask.id: subtask for subtask in subtasks}
        remaining = {subtask.id: set(subtask.dependencies) for subtask in subtasks}
        completed: set[str] = set()
        ordered: list[Subtask] = []
        layers: list[list[str]] = []
        while remaining:
            ready = [subtask.id for subtask in subtasks if subtask.id in remaining and remaining[subtask.id] <= completed]
            if not ready:
                raise ValueError("TaskSpec dependencies must form a DAG.")
            layers.append(ready)
            ordered.extend(by_id[subtask_id] for subtask_id in ready)
            completed.update(ready)
            for subtask_id in ready:
                remaining.pop(subtask_id)
        return ordered, layers

    def _incoming_protocols(
        self,
        task_spec: TaskSpec,
        subtask: Subtask,
        to_agent: str,
        agent_by_subtask: dict[str, str],
        role_by_agent: dict[str, str],
        output_by_subtask: dict[str, str],
        memory: CollaborationMemory | None,
        allow_protocol_candidates: bool,
    ) -> list[dict[str, Any]]:
        protocols: list[dict[str, Any]] = []
        for dependency in subtask.dependencies:
            from_agent = agent_by_subtask[dependency]
            protocol = self._protocol_for_transition(
                from_agent,
                to_agent,
                memory,
                task_spec,
                allow_protocol_candidates,
                role_by_agent.get(from_agent),
                role_by_agent.get(to_agent),
            )
            if protocol:
                protocols.append({**protocol, "from_artifact": output_by_subtask[dependency]})
        return protocols

    def _protocol_for_transition(
        self,
        from_agent: str,
        to_agent: str,
        memory: CollaborationMemory | None,
        task_spec: TaskSpec | None = None,
        allow_protocol_candidates: bool = True,
        from_role: str | None = None,
        to_role: str | None = None,
    ) -> dict[str, Any]:
        if not memory:
            return {}
        graph = memory.metadata.get("protocol_graph", {})
        if not isinstance(graph, dict):
            return {}
        role_seeds = [
            value
            for value in graph.values()
            if isinstance(value, dict)
            and value.get("status") == "active_seed"
            and value.get("from_role") == from_role
            and value.get("to_role") == to_role
            and self._protocol_applies(value, task_spec)
        ]
        seed = max(role_seeds, key=self._protocol_quality_key) if role_seeds else None
        active = [
            value
            for value in graph.values()
            if isinstance(value, dict)
            and value.get("status") == "active"
            and value.get("from_agent") == from_agent
            and value.get("to_agent") == to_agent
            and self._protocol_applies(value, task_spec)
        ]
        probes = [
            value
            for value in graph.values()
            if isinstance(value, dict)
            and value.get("status") == "candidate"
            and value.get("probe_ready")
            and value.get("from_agent") == from_agent
            and value.get("to_agent") == to_agent
            and self._protocol_applies(value, task_spec)
        ]
        selected_active = max(active, key=self._protocol_quality_key) if active else None
        if not allow_protocol_candidates or not probes:
            return self._merge_role_seed(seed, selected_active)

        family = self._task_family(task_spec)
        eligible_probes = [
            item
            for item in probes
            if len(item.get("trial_task_ids_by_family", {}).get(family, []))
            < self.MAX_CANDIDATE_TRIALS_PER_FAMILY
        ]
        if not eligible_probes:
            return self._merge_role_seed(seed, selected_active)
        probe = max(
            eligible_probes,
            key=lambda item: (
                -len(item.get("trial_task_ids_by_family", {}).get(family, [])),
                *self._candidate_probe_key(item),
            ),
        )
        should_probe = (
            selected_active is None
            or self._probe_bucket(task_spec, probe) < self.CANDIDATE_PROBE_RATE
        )
        if not should_probe:
            return self._merge_role_seed(seed, selected_active)
        selected = dict(probe)
        selected["trial_task_family"] = family
        selected["selection_mode"] = "candidate_probe"
        return self._merge_role_seed(seed, selected)

    def _merge_role_seed(
        self, seed: dict[str, Any] | None, learned: dict[str, Any] | None
    ) -> dict[str, Any]:
        if not seed and not learned:
            return {}
        if not learned:
            selected = dict(seed or {})
            selected["selection_mode"] = "role_seed_fallback"
            return selected
        if not seed:
            return dict(learned)
        selected = dict(learned)
        seed_instruction = str(seed.get("instruction", "")).strip()
        learned_instruction = str(learned.get("instruction", "")).strip()
        selected["instruction"] = "\n".join(
            item for item in (seed_instruction, learned_instruction) if item
        )
        learned_schema = learned.get("payload_schema", {})
        selected["payload_schema"] = dict(learned_schema) if isinstance(learned_schema, dict) else {}
        selected["seed_recommended_schema"] = dict(seed.get("payload_schema", {}))
        selected["inherited_seed_protocol_id"] = seed.get("protocol_id")
        # A learned agent-specific rule keeps its own enforcement policy; the seed only adds guidance.
        selected["selection_mode"] = selected.get("selection_mode", "agent_rule_with_role_seed")
        return selected

    def _protocol_applies(
        self, protocol: dict[str, Any], task_spec: TaskSpec | None
    ) -> bool:
        applicability = protocol.get("applicability", {})
        if not isinstance(applicability, dict) or not applicability or task_spec is None:
            return True
        task_type = str(task_spec.metadata.get("task_type", "general")).lower()
        task_types = self._string_set(applicability.get("task_types", []))
        if task_types and task_type not in task_types:
            return False
        apps = self._string_set(task_spec.metadata.get("relevant_apps", []))
        apps_all = self._string_set(applicability.get("apps_all", []))
        apps_any = self._string_set(applicability.get("apps_any", []))
        if apps_all and not apps_all <= apps:
            return False
        if apps_any and not apps_any & apps:
            return False
        functions = {item.lower() for item in task_spec.required_functions}
        functions_all = self._string_set(applicability.get("required_functions_all", []))
        functions_any = self._string_set(applicability.get("required_functions_any", []))
        if functions_all and not functions_all <= functions:
            return False
        if functions_any and not functions_any & functions:
            return False
        operations = self._string_set(applicability.get("operation_types", []))
        operation = str(task_spec.metadata.get("operation_type", "general")).lower()
        if operations and operation not in operations:
            return False
        keywords = self._string_set(applicability.get("keywords_any", []))
        if keywords and not any(keyword in task_spec.raw_task.lower() for keyword in keywords):
            return False
        return True

    def _task_family(self, task_spec: TaskSpec | None) -> str:
        if task_spec is None:
            return "general"
        task_type = str(task_spec.metadata.get("task_type", "general"))
        operation = str(task_spec.metadata.get("operation_type", "general"))
        apps = ",".join(
            sorted(self._string_set(task_spec.metadata.get("relevant_apps", [])))
        ) or "no_app"
        return f"{task_type}:{operation}:{apps}"

    def _probe_bucket(self, task_spec: TaskSpec | None, protocol: dict[str, Any]) -> float:
        task_id = task_spec.task_id if task_spec else "unknown"
        payload = f"{task_id}|{protocol.get('protocol_id', '')}"
        digest = sha1(payload.encode("utf-8")).hexdigest()[:8]
        return int(digest, 16) / 0xFFFFFFFF

    def _candidate_probe_key(self, protocol: dict[str, Any]) -> tuple[int, int, int]:
        return (
            len(protocol.get("task_supported_ids", [])),
            len(protocol.get("locally_valid_task_ids", [])),
            -len(protocol.get("failed_task_ids", [])),
        )

    def _protocol_quality_key(self, protocol: dict[str, Any]) -> tuple[int, int, int]:
        return (
            len(protocol.get("task_supported_ids", [])),
            len(protocol.get("locally_valid_task_ids", protocol.get("successful_task_ids", []))),
            -len(protocol.get("failed_task_ids", [])),
        )

    def _string_set(self, value: object) -> set[str]:
        if not isinstance(value, list):
            return set()
        return {str(item).strip().lower() for item in value if str(item).strip()}


class LLMCollaborationPlanner(DAGPlanner):
    """Use an LLM to refine a constrained execution DAG, then compile it safely."""

    def __init__(self, llm_client: LLMClient | None = None, skill_candidate_limit: int = 3) -> None:
        self.llm_client = llm_client
        self.skill_candidate_limit = skill_candidate_limit

    def build(
        self,
        task_spec: TaskSpec,
        assignments: dict[str, str],
        agents: list[Agent],
        retriever: SkillRetriever,
        collaboration_memory: CollaborationMemory | None = None,
        skill_overrides: dict[str, str | None] | None = None,
        allow_protocol_candidates: bool = True,
    ) -> Plan:
        if not self.llm_client:
            plan = super().build(
                task_spec,
                assignments,
                agents,
                retriever,
                collaboration_memory,
                skill_overrides,
                allow_protocol_candidates,
            )
            plan.metadata["planner_source"] = "deterministic_compiler"
            return plan
        proposal = self._propose(task_spec, assignments, agents, retriever, collaboration_memory)
        validated = self._validate_proposal(proposal, task_spec, assignments, agents, retriever)
        if not validated:
            plan = super().build(
                task_spec,
                assignments,
                agents,
                retriever,
                collaboration_memory,
                skill_overrides,
                allow_protocol_candidates,
            )
            plan.metadata["planner_source"] = "deterministic_fallback"
            return plan

        original_dependencies = {item.id: list(item.dependencies) for item in task_spec.subtasks}
        for subtask in task_spec.subtasks:
            subtask.dependencies = list(validated["dependencies"][subtask.id])
        plan = super().build(
            task_spec,
            assignments,
            agents,
            retriever,
            collaboration_memory,
            validated["skill_overrides"],
            allow_protocol_candidates,
        )
        plan.metadata.update(
            {
                "planner_source": "llm_collaboration_planner",
                "original_dependencies": original_dependencies,
                "llm_plan_rationales": validated["rationales"],
            }
        )
        task_spec.metadata["planning_source"] = "llm_collaboration_planner"
        task_spec.metadata["original_dependencies"] = original_dependencies
        return plan

    def _propose(
        self,
        task_spec: TaskSpec,
        assignments: dict[str, str],
        agents: list[Agent],
        retriever: SkillRetriever,
        memory: CollaborationMemory | None,
    ) -> object:
        agent_by_id = {agent.id: agent for agent in agents}
        skills = {
            subtask.id: [
                {"id": skill.id, "name": skill.name, "trigger": skill.trigger}
                for skill in retriever.candidates(agent_by_id[assignments[subtask.id]], subtask, self.skill_candidate_limit)
            ]
            for subtask in task_spec.subtasks
        }
        active_protocols = []
        if memory and isinstance(memory.metadata.get("protocol_graph"), dict):
            active_protocols = [
                {
                    "from_agent": value.get("from_agent"),
                    "to_agent": value.get("to_agent"),
                    "instruction": value.get("instruction"),
                }
                for value in memory.metadata["protocol_graph"].values()
                if isinstance(value, dict)
                and value.get("status") in {"active", "active_seed"}
                and self._protocol_applies(value, task_spec)
            ]
        prompt = {
            "task": task_spec.raw_task,
            "subtasks": [
                {
                    "id": item.id,
                    "description": item.description,
                    "required_role": item.required_role,
                    "initial_dependencies": item.dependencies,
                    "assigned_agent": assignments[item.id],
                    "skill_candidates": skills[item.id],
                }
                for item in task_spec.subtasks
            ],
            "active_protocols": active_protocols,
            "instruction": (
                "Return JSON only: {steps:[{subtask_id,agent_id,skill_id,dependencies,rationale}]}. "
                "Include every subtask exactly once. Keep each assigned_agent unchanged: role assignment "
                "is fixed. skill_id must be one of the listed candidates or null. You may refine dependencies "
                "to expose useful parallel work or required information flow, but they must form a DAG. "
                "Use active protocols only on matching upstream/downstream agent transitions. For AppWorld, "
                "keep exactly one App Executor, make it depend on its preparation work, and make State Verifier "
                "depend on the App Executor. Do not plan individual environment API actions."
            ),
        }
        try:
            response = chat_for_json(
                self.llm_client,
                [
                    {"role": "system", "content": "You are a constrained multi-agent collaboration planner."},
                    {"role": "user", "content": json.dumps(prompt, ensure_ascii=False)},
                ],
                temperature=0.1,
                max_tokens=1600,
            )
            return self._extract_json(response)
        except Exception:
            return None

    def _validate_proposal(
        self,
        proposal: object,
        task_spec: TaskSpec,
        assignments: dict[str, str],
        agents: list[Agent],
        retriever: SkillRetriever,
    ) -> dict[str, Any] | None:
        if not isinstance(proposal, dict) or not isinstance(proposal.get("steps"), list):
            return None
        by_id = {item.id: item for item in task_spec.subtasks}
        agent_by_id = {agent.id: agent for agent in agents}
        dependencies: dict[str, list[str]] = {}
        overrides: dict[str, str | None] = {}
        rationales: dict[str, str] = {}
        for item in proposal["steps"]:
            if not isinstance(item, dict):
                return None
            subtask_id = str(item.get("subtask_id", "")).strip()
            if subtask_id not in by_id or subtask_id in dependencies:
                return None
            agent_id = str(item.get("agent_id", "")).strip()
            if agent_id != assignments[subtask_id] or agent_id not in agent_by_id:
                return None
            raw_dependencies = item.get("dependencies", [])
            if not isinstance(raw_dependencies, list):
                return None
            edge_ids = [str(value).strip() for value in raw_dependencies if str(value).strip()]
            if len(set(edge_ids)) != len(edge_ids) or subtask_id in edge_ids or not set(edge_ids) <= set(by_id):
                return None
            skill_id = item.get("skill_id")
            if skill_id is not None:
                skill_id = str(skill_id)
                allowed = {skill.id for skill in retriever.candidates(agent_by_id[agent_id], by_id[subtask_id], self.skill_candidate_limit)}
                if skill_id not in allowed:
                    return None
            dependencies[subtask_id] = edge_ids
            overrides[subtask_id] = skill_id
            rationales[subtask_id] = str(item.get("rationale", "")).strip()
        if set(dependencies) != set(by_id) or not self._is_valid_dependencies(dependencies):
            return None
        if not self._is_safe_appworld_plan(task_spec, dependencies):
            return None
        return {"dependencies": dependencies, "skill_overrides": overrides, "rationales": rationales}

    def _is_valid_dependencies(self, dependencies: dict[str, list[str]]) -> bool:
        remaining = {key: set(value) for key, value in dependencies.items()}
        completed: set[str] = set()
        while remaining:
            ready = [key for key, values in remaining.items() if values <= completed]
            if not ready:
                return False
            completed.update(ready)
            for key in ready:
                remaining.pop(key)
        return True

    def _is_safe_appworld_plan(self, task_spec: TaskSpec, dependencies: dict[str, list[str]]) -> bool:
        executors = [item.id for item in task_spec.subtasks if item.required_role == "App Executor"]
        verifiers = [item.id for item in task_spec.subtasks if item.required_role == "State Verifier"]
        if not executors and not verifiers:
            return True
        return len(executors) == 1 and bool(verifiers) and bool(dependencies[executors[0]]) and all(executors[0] in dependencies[item] for item in verifiers)

    def _extract_json(self, response: str) -> object:
        start, end = response.find("{"), response.rfind("}")
        if start < 0 or end <= start:
            return None
        try:
            return json.loads(response[start : end + 1])
        except json.JSONDecodeError:
            return None



# Kept as a compatibility name for existing experiment runners and imports.
SequentialPlanner = DAGPlanner
