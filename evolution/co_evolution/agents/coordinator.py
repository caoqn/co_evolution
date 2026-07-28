from __future__ import annotations

from co_evolution.planning.decomposer import TaskDecomposer
from co_evolution.planning.planner import LLMCollaborationPlanner, SequentialPlanner
from co_evolution.planning.role_assigner import RoleAssigner
from co_evolution.schemas import Agent, CollaborationMemory, Plan, TaskSpec
from co_evolution.skills.retriever import SkillRetriever


class Coordinator:
    def __init__(
        self,
        agents: list[Agent],
        decomposer: TaskDecomposer,
        role_assigner: RoleAssigner,
        planner: SequentialPlanner | LLMCollaborationPlanner,
        retriever: SkillRetriever,
    ) -> None:
        self.agents = agents
        self.decomposer = decomposer
        self.role_assigner = role_assigner
        self.planner = planner
        self.retriever = retriever
        self.assignment_metadata: dict[str, object] = {}

    def prepare(
        self,
        raw_task: str,
        task_type: str | None = None,
        collaboration_memory: CollaborationMemory | None = None,
        use_team_templates: bool = True,
        allow_protocol_candidates: bool = True,
    ) -> tuple[TaskSpec, Plan]:
        self.decomposer.set_available_roles([agent.role for agent in self.agents])
        task_spec = self.decomposer.decompose(raw_task)
        task_spec.metadata.setdefault("task_type", task_type or "general")
        task_spec.metadata["allow_protocol_candidates"] = allow_protocol_candidates
        task_spec.metadata["allow_template_candidates"] = allow_protocol_candidates
        task_spec.metadata["allow_skill_candidates"] = allow_protocol_candidates
        assignments = self.role_assigner.assign(
            task_spec,
            self.agents,
            collaboration_memory,
            use_team_templates=use_team_templates,
        )
        self.assignment_metadata = {
            **self.role_assigner.last_metadata,
            "task_type": task_type,
        }
        plan = self.planner.build(
            task_spec,
            assignments,
            self.agents,
            self.retriever,
            collaboration_memory=collaboration_memory,
            allow_protocol_candidates=allow_protocol_candidates,
        )
        plan.metadata["assignment_metadata"] = dict(self.assignment_metadata)
        return task_spec, plan
