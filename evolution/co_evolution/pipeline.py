from __future__ import annotations

from pathlib import Path
from dataclasses import asdict

from co_evolution.agents.coordinator import Coordinator
from co_evolution.evaluation.evaluator import Evaluator
from co_evolution.evolution.collaboration_updater import CollaborationUpdater
from co_evolution.evolution.collaboration_reflection import (
    CollaborationReflection,
    CollaborationReflectionAdapter,
    LLMCollaborationReflectionProvider,
)
from co_evolution.evolution.outcome_attribution import assess_evolution_outcome
from co_evolution.evolution.probe_validator import ProbeValidator
from co_evolution.evolution.skill_proposal_builder import SkillProposalBuilder
from co_evolution.evolution.skill_updater import SkillUpdater
from co_evolution.execution.executor import Executor
from co_evolution.execution.trajectory_logger import TrajectoryLogger
from co_evolution.llm.client import LLMClient
from co_evolution.planning.decomposer import TaskDecomposer
from co_evolution.planning.planner import LLMCollaborationPlanner
from co_evolution.planning.role_assigner import RoleAssigner
from co_evolution.schemas import Agent, Evaluation, Skill, SkillEvolutionRecord, Trajectory
from co_evolution.skills.failure_bank import FailurePatternBank
from co_evolution.skills.private_bank import PrivateSkillBank
from co_evolution.skills.retriever import SkillRetriever
from co_evolution.skills.reviewer import SkillReviewer
from co_evolution.skills.shared_bank import SharedSkillBank
from co_evolution.skills.skillmaster_bank import SkillMasterBankView
from co_evolution.storage.jsonl_store import JsonlStore
from co_evolution.tools.file_tools import FileTool
from co_evolution.tools.web_tools import WebTool


class CoEvolutionPipeline:
    def __init__(
        self,
        agents: list[Agent],
        seed_skills: list[Skill],
        output_dir: str | Path = "runs/default",
        decomposer: TaskDecomposer | None = None,
        llm_client: LLMClient | None = None,
        file_tool: FileTool | None = None,
        web_tool: WebTool | None = None,
    ) -> None:
        self.agents = agents
        self.llm_client = llm_client
        self.file_tool = file_tool
        self.web_tool = web_tool
        self.private_bank = PrivateSkillBank()
        self.shared_bank = SharedSkillBank(seed_skills)
        self.failure_bank = FailurePatternBank()
        self.retriever = SkillRetriever(self.private_bank, self.shared_bank)
        self.coordinator = Coordinator(
            agents=agents,
            decomposer=decomposer or TaskDecomposer(llm_client=llm_client),
            role_assigner=RoleAssigner(),
            planner=LLMCollaborationPlanner(llm_client=llm_client),
            retriever=self.retriever,
        )
        self.evaluator = Evaluator()
        self.skill_updater = SkillUpdater(
            private_bank=self.private_bank,
            shared_bank=self.shared_bank,
            reviewer=SkillReviewer(),
            validator=ProbeValidator(),
            failure_bank=self.failure_bank,
            proposal_builder=SkillProposalBuilder(),
            llm_client=llm_client,
            agent_roles={agent.id: agent.role for agent in agents},
        )
        self.collaboration_updater = CollaborationUpdater()
        self.collaboration_reflection_adapter = CollaborationReflectionAdapter(
            LLMCollaborationReflectionProvider(llm_client) if llm_client else None
        )
        self.logger = TrajectoryLogger(JsonlStore(Path(output_dir) / "trajectories.jsonl"))

    def skillmaster_bank_view(self) -> dict[str, object]:
        return SkillMasterBankView(self.private_bank, self.shared_bank, self.failure_bank).to_dict()

    def run_task(
        self,
        raw_task: str,
        task_type: str = "general",
        update: bool = True,
        use_team_templates: bool = True,
    ) -> dict[str, object]:
        prior_collaboration_memory = self.collaboration_updater.memories.get(task_type)
        task_spec, plan = self.coordinator.prepare(
            raw_task,
            task_type=task_type,
            collaboration_memory=prior_collaboration_memory,
            use_team_templates=use_team_templates,
            allow_protocol_candidates=update,
        )
        executor = Executor(
            agents=self.agents,
            skills=self.private_bank.all_skills() + self.shared_bank.list_all(),
            llm_client=self.llm_client,
            file_tool=self.file_tool,
            web_tool=self.web_tool,
        )
        trajectory: Trajectory = executor.run(task_spec, plan)
        evaluation: Evaluation = self.evaluator.evaluate(trajectory)
        return self.complete_task_run(task_spec, plan, trajectory, evaluation, task_type, update)

    def complete_task_run(
        self,
        task_spec,
        plan,
        trajectory: Trajectory,
        evaluation: Evaluation,
        task_type: str,
        update: bool,
    ) -> dict[str, object]:
        """Persist a completed external-environment rollout and optionally evolve banks."""
        outcome = assess_evolution_outcome(trajectory, evaluation)
        if update:
            if outcome["collaboration_learning_eligible"]:
                collaboration_reflection = self.collaboration_reflection_adapter.reflect(
                    task_type,
                    task_spec,
                    plan,
                    trajectory,
                    evaluation,
                    self.agents,
                )
                collaboration_diagnostics = dict(
                    self.collaboration_reflection_adapter.last_diagnostics
                )
            else:
                collaboration_reflection = CollaborationReflection()
                collaboration_diagnostics = {
                    "status": "skipped",
                    "reason": outcome["category"],
                }
            trajectory.metadata["collaboration_reflection"] = {
                "protocol_updates": [
                    proposal.to_dict() for proposal in collaboration_reflection.protocol_updates
                ],
                "team_template_update": (
                    collaboration_reflection.team_template_update.to_dict()
                    if collaboration_reflection.team_template_update
                    else None
                ),
                "diagnostics": collaboration_diagnostics,
            }
            collaboration_memory = self.collaboration_updater.update(
                task_type,
                plan,
                trajectory,
                evaluation,
                agents=self.agents,
                reflection=collaboration_reflection,
                task_spec=task_spec,
            )
            skill_evolution: SkillEvolutionRecord = self.skill_updater.update(
                trajectory,
                evaluation,
            )
        else:
            skill_evolution = SkillEvolutionRecord(task_id=trajectory.task_id)
            skill_evolution.metadata["private_skill_count"] = len(self.private_bank.all_skills())
            skill_evolution.metadata["shared_skill_count"] = len(self.shared_bank.list_all())
            skill_evolution.metadata["failure_pattern_count"] = len(self.failure_bank.list_all())
            skill_evolution.metadata["skill_edit_counts"] = {}
            skill_evolution.metadata["rl_update_enabled"] = False
            collaboration_memory = self.collaboration_updater.memories.get(task_type)

        trajectory.metadata["skill_evolution"] = asdict(skill_evolution)
        self.logger.log(trajectory)

        return {
            "task_spec": task_spec,
            "plan": plan,
            "trajectory": trajectory,
            "evaluation": evaluation,
            "skill_evolution": skill_evolution,
            "skillmaster_bank": self.skillmaster_bank_view(),
            "accepted_skills": skill_evolution.accepted_private_skills + skill_evolution.shared_promotions,
            "collaboration_memory": collaboration_memory,
            "collaboration_reflection": collaboration_reflection if update else None,
            "assignment_metadata": self.coordinator.assignment_metadata,
            "planning_metadata": plan.metadata,
        }
