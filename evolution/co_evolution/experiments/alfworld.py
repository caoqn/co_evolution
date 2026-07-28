from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from co_evolution import CoEvolutionPipeline
from co_evolution.evaluation.evaluator import Evaluator
from co_evolution.llm.client import build_llm_client
from co_evolution.planning.decomposer import TaskDecomposer
from co_evolution.schemas import Agent, Evaluation, Skill, Subtask, TaskSpec, Trajectory
from co_evolution.storage.bank_store import BankStore
from co_evolution.storage.jsonl_store import JsonlStore


@dataclass
class AlfworldMemoryTask:
    task_id: str
    goal: str
    category: str
    outcome: str
    contextual_description: str
    trajectory_summary: str

    @property
    def success(self) -> bool:
        return self.outcome.lower() == "success"

    def to_prompt(self) -> str:
        return (
            f"Task ID: {self.task_id}\n"
            f"ALFWorld offline memory task.\n"
            f"Category: {self.category}\n"
            f"Goal: {self.goal}\n"
            f"Contextual description: {self.contextual_description}\n"
            f"Reference trajectory summary: {self.trajectory_summary}\n"
            "Follow the ALFWorld Planner -> Explorer -> Actor -> Verifier workflow."
        )


class AlfworldMemoryLoader:
    def __init__(
        self,
        data_path: str | Path = "data/alfworld/generated_memories.json",
    ) -> None:
        self.data_path = Path(data_path)

    def load_train(self) -> list[AlfworldMemoryTask]:
        return self._load_many()[::2]

    def load_test(self) -> list[AlfworldMemoryTask]:
        return self._load_many()[1::2]

    def _load_many(self) -> list[AlfworldMemoryTask]:
        rows = json.loads(self.data_path.read_text(encoding="utf-8"))
        return [self._task_from_row(row) for row in rows]

    def _task_from_row(self, row: dict) -> AlfworldMemoryTask:
        content = row.get("content", {})
        task_meta = content.get("task_meta", {})
        description = str(row.get("contextual_description", ""))
        return AlfworldMemoryTask(
            task_id=str(row.get("memory_id", "")),
            goal=str(task_meta.get("original_goal") or self._goal_from_description(description)),
            category=self._category_from_description(description),
            outcome=str(row.get("tags", {}).get("outcome", "Unknown")),
            contextual_description=description,
            trajectory_summary=self._trajectory_summary(content),
        )

    def _category_from_description(self, description: str) -> str:
        match = re.search(r"classified as '([^']+)'", description)
        return match.group(1) if match else "general"

    def _goal_from_description(self, description: str) -> str:
        match = re.search(r" to (.+?)\.", description)
        return match.group(1) if match else description

    def _trajectory_summary(self, content: dict) -> str:
        refined = content.get("refined_trajectory") or {}
        trajectory = refined.get("refined_trajectory", []) if isinstance(refined, dict) else []
        lines: list[str] = []
        for step in trajectory[:8]:
            action = str(step.get("action", "")).strip()
            observation = str(step.get("critical_observation", "")).strip()
            reasoning = str(step.get("reasoning", "")).strip()
            if action:
                lines.append(f"- action={action}; observation={observation}; reasoning={reasoning}")
        return "\n".join(lines) or "No trajectory summary available."


class AlfworldTaskDecomposer(TaskDecomposer):
    def decompose(self, raw_task: str) -> TaskSpec:
        task_id = self._extract_line(raw_task, "Task ID") or "alfworld_unknown_task"
        if self.llm_client:
            llm_task_spec = self._decompose_with_llm(raw_task)
            if llm_task_spec:
                llm_task_spec.task_id = task_id
                llm_task_spec.metadata["decomposition_source"] = "alfworld_llm"
                return llm_task_spec
        category = self._extract_line(raw_task, "Category") or "general"
        goal = self._extract_line(raw_task, "Goal") or raw_task
        subtasks = [
            Subtask(
                id="s1",
                description=f"Understand ALFWorld goal and identify required subgoals: {goal}",
                required_role="Planner Agent",
                required_functions=["alfworld_planning", category],
                dependencies=[],
            ),
            Subtask(
                id="s2",
                description="Explore likely receptacles, surfaces, and object locations.",
                required_role="Explorer Agent",
                required_functions=["alfworld_exploration", category],
                dependencies=["s1"],
            ),
            Subtask(
                id="s3",
                description="Construct a concise action policy for the ALFWorld goal.",
                required_role="Actor Agent",
                required_functions=["alfworld_action_policy", category],
                dependencies=["s1", "s2"],
            ),
            Subtask(
                id="s4",
                description="Verify whether the trajectory satisfies the goal and identify failure causes.",
                required_role="Verifier Agent",
                required_functions=["alfworld_verification", category],
                dependencies=["s3"],
            ),
        ]
        return TaskSpec(
            task_id=task_id,
            raw_task=raw_task,
            subtasks=subtasks,
            required_roles=sorted({item.required_role for item in subtasks}),
            required_functions=sorted({fn for item in subtasks for fn in item.required_functions}),
            metadata={"decomposition_source": "alfworld_dag_template"},
        )

    def _extract_line(self, raw_task: str, key: str) -> str:
        match = re.search(rf"^{re.escape(key)}:\s*(.+)$", raw_task, flags=re.MULTILINE)
        return match.group(1).strip() if match else ""


class AlfworldOfflineEvaluator(Evaluator):
    def __init__(self, task_success: dict[str, bool]) -> None:
        self.task_success = task_success

    def evaluate(self, trajectory: Trajectory) -> Evaluation:
        success = self.task_success.get(trajectory.task_id, False)
        task_score = 1.0 if success else 0.25
        subtask_scores = {
            call.subtask_id: (1.0 if success else self._failed_subtask_score(call.subtask_id))
            for call in trajectory.skill_calls
        }
        failure_analysis = [] if success else ["alfworld_offline_failure"]
        return Evaluation(
            task_id=trajectory.task_id,
            task_score=task_score,
            subtask_scores=subtask_scores,
            failure_analysis=failure_analysis,
            feedback_available=True,
            feedback_source="alfworld_environment",
        )

    def _failed_subtask_score(self, subtask_id: str) -> float:
        return 0.55 if subtask_id in {"s1", "s2"} else 0.25


class AlfworldExperimentRunner:
    def __init__(
        self,
        *,
        bank_dir: str | Path = "runs/alfworld/banks",
        output_dir: str | Path = "runs/alfworld",
        model_name: str = "mock",
        real_llm: bool = False,
        llm_provider: str = "config",
    ) -> None:
        self.bank_store = BankStore(bank_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.model_name = model_name
        self.real_llm = real_llm
        self.llm_provider = llm_provider

    def build_pipeline(self, tasks: list[AlfworldMemoryTask]) -> CoEvolutionPipeline:
        llm_client = build_llm_client(provider=self.llm_provider) if self.real_llm else None
        pipeline = CoEvolutionPipeline(
            agents=self.build_agents(),
            seed_skills=self.build_seed_skills(),
            output_dir=self.output_dir / "trajectories",
            decomposer=AlfworldTaskDecomposer(llm_client=llm_client),
            llm_client=llm_client,
        )
        pipeline.evaluator = AlfworldOfflineEvaluator({task.task_id: task.success for task in tasks})
        if self.bank_store.exists():
            self.bank_store.load(
                private_bank=pipeline.private_bank,
                shared_bank=pipeline.shared_bank,
                failure_bank=pipeline.failure_bank,
                collaboration_updater=pipeline.collaboration_updater,
            )
        return pipeline

    def train(self, tasks: list[AlfworldMemoryTask], limit: int | None = None) -> dict[str, float]:
        selected = tasks[:limit]
        pipeline = self.build_pipeline(selected)
        rows = []
        for task in selected:
            result = pipeline.run_task(task.to_prompt(), task_type=f"alfworld_{task.category}", update=True)
            rows.append(self._result_row(task, result, split="train"))
            self.bank_store.save(
                private_bank=pipeline.private_bank,
                shared_bank=pipeline.shared_bank,
                failure_bank=pipeline.failure_bank,
                collaboration_updater=pipeline.collaboration_updater,
            )
        self._write_rows("train_results.jsonl", rows)
        return self._summary(rows)

    def test(self, tasks: list[AlfworldMemoryTask], limit: int | None = None) -> dict[str, float]:
        selected = tasks[:limit]
        pipeline = self.build_pipeline(selected)
        rows = []
        for task in selected:
            result = pipeline.run_task(task.to_prompt(), task_type=f"alfworld_{task.category}", update=False)
            rows.append(self._result_row(task, result, split="test"))
        self._write_rows("test_results.jsonl", rows)
        return self._summary(rows)

    def build_agents(self) -> list[Agent]:
        return [
            Agent("alf_planner", "Planner Agent", "Plan ALFWorld household subgoals."),
            Agent("alf_explorer", "Explorer Agent", "Search objects, receptacles, and room evidence."),
            Agent("alf_actor", "Actor Agent", "Construct valid ALFWorld action policies."),
            Agent("alf_verifier", "Verifier Agent", "Check goal completion and failure causes."),
        ]

    def build_seed_skills(self) -> list[Skill]:
        return [
            Skill("alfworld_planning", "ALFWorld Planning", "shared", ["alfworld_planning"], "Decompose the household goal into ordered subgoals."),
            Skill("alfworld_exploration", "ALFWorld Exploration", "shared", ["alfworld_exploration"], "Search plausible receptacles and surfaces systematically."),
            Skill("alfworld_action_policy", "ALFWorld Action Policy", "shared", ["alfworld_action_policy"], "Produce concise actions: navigate, open, take, transform, place, done."),
            Skill("alfworld_verification", "ALFWorld Verification", "shared", ["alfworld_verification"], "Check whether object state and placement satisfy the goal."),
            *self._skillmaster_seed_skills(),
        ]

    def _skillmaster_seed_skills(self) -> list[Skill]:
        path = Path("data/alfworld/seed_skills.json")
        if not path.exists():
            return []
        payload = json.loads(path.read_text(encoding="utf-8"))
        skills: list[Skill] = []
        for item in payload.get("general_skills", []):
            skills.append(self._skill_from_skillmaster(item, "general"))
        for category, items in payload.get("task_specific_skills", {}).items():
            for item in items:
                skills.append(self._skill_from_skillmaster(item, category))
        return skills

    def _skill_from_skillmaster(self, item: dict, category: str) -> Skill:
        return Skill(
            id=str(item.get("skill_id")),
            name=str(item.get("title")),
            scope="shared",
            trigger=[category, str(item.get("when_to_apply", ""))],
            procedure=str(item.get("principle", "")),
            metadata={"alfworld_category": category, "source": "data/alfworld/seed_skills.json"},
        )

    def _result_row(self, task: AlfworldMemoryTask, result: dict[str, object], split: str) -> dict[str, object]:
        evaluation = result["evaluation"]
        skill_evolution = result["skill_evolution"]
        trajectory = result["trajectory"]
        return {
            "split": split,
            "task_id": task.task_id,
            "category": task.category,
            "goal": task.goal,
            "gold_success": task.success,
            "task_score": evaluation.task_score,
            "predicted_success": evaluation.task_score >= 0.6,
            "success_match": (evaluation.task_score >= 0.6) == task.success,
            "selected_skills": [
                {"agent_id": call.agent_id, "subtask_id": call.subtask_id, "skill_id": call.skill_id}
                for call in trajectory.skill_calls
            ],
            "skill_edit_counts": skill_evolution.metadata.get("skill_edit_counts", {}),
            "assignment_metadata": result.get("assignment_metadata", {}),
            "bank_counts": {
                "private": skill_evolution.metadata.get("private_skill_count", 0),
                "shared": skill_evolution.metadata.get("shared_skill_count", 0),
                "failure": skill_evolution.metadata.get("failure_pattern_count", 0),
            },
        }

    def _summary(self, rows: list[dict[str, object]]) -> dict[str, float]:
        if not rows:
            return {"num_tasks": 0.0, "avg_task_score": 0.0, "success_match": 0.0}
        return {
            "num_tasks": float(len(rows)),
            "avg_task_score": sum(float(row["task_score"]) for row in rows) / len(rows),
            "success_match": sum(1.0 for row in rows if row["success_match"]) / len(rows),
        }

    def _write_rows(self, filename: str, rows: list[dict[str, object]]) -> None:
        store = JsonlStore(self.output_dir / filename)
        for row in rows:
            store.append(row)
