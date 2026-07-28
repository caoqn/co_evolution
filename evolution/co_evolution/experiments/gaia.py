from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

from co_evolution import CoEvolutionPipeline
from co_evolution.evaluation.evaluator import Evaluator
from co_evolution.llm.client import build_llm_client
from co_evolution.planning.decomposer import TaskDecomposer
from co_evolution.schemas import Agent, Evaluation, Skill, Subtask, TaskSpec, Trajectory
from co_evolution.storage.bank_store import BankStore
from co_evolution.storage.jsonl_store import JsonlStore
from co_evolution.tools.file_tools import FileTool
from co_evolution.tools.web_tools import WebTool


@dataclass
class GaiaTask:
    task_id: str
    question: str
    level: int
    final_answer: str
    file_name: str = ""
    solveable: bool = True

    def to_prompt(self) -> str:
        file_line = f"\nAttached file: {self.file_name}" if self.file_name else ""
        return (
            f"GAIA Level {self.level} question.\n"
            f"Question: {self.question}"
            f"{file_line}\n"
            "Follow the GAIA PlanAgent -> FileAgent/WebAgent -> AnswerAgent workflow."
        )


class GaiaDatasetLoader:
    def __init__(self, data_root: str | Path = "data/gaia") -> None:
        self.data_root = Path(data_root)

    def load_train(self, levels: Iterable[int] = (1, 2, 3)) -> list[GaiaTask]:
        return self._load_many("train", levels)

    def load_test(self, levels: Iterable[int] = (1, 2, 3)) -> list[GaiaTask]:
        return self._load_many("test", levels)

    def _load_many(self, split: str, levels: Iterable[int]) -> list[GaiaTask]:
        tasks: list[GaiaTask] = []
        for level in levels:
            path = self.data_root / f"level_{level}_{split}_100.json"
            if not path.exists():
                path = self.data_root / f"level_{level}_{split}_20.json"
            if path.exists():
                tasks.extend(self._load_file(path))
        return tasks

    def _load_file(self, path: Path) -> list[GaiaTask]:
        rows = json.loads(path.read_text(encoding="utf-8"))
        tasks: list[GaiaTask] = []
        for row in rows:
            tasks.append(
                GaiaTask(
                    task_id=str(row["task_id"]),
                    question=str(row["Question"]),
                    level=int(row["Level"]),
                    final_answer=str(row.get("Final answer", "")),
                    file_name=str(row.get("file_name", "") or ""),
                    solveable=bool(row.get("solveable", True)),
                )
            )
        return tasks


class GaiaTaskDecomposer(TaskDecomposer):
    def decompose(self, raw_task: str) -> TaskSpec:
        task_id = self._extract_task_id(raw_task)
        if self.llm_client:
            llm_task_spec = self._decompose_with_llm(raw_task)
            if llm_task_spec:
                llm_task_spec.task_id = task_id
                llm_task_spec.metadata["decomposition_source"] = "gaia_llm"
                return llm_task_spec
        has_file = "Attached file:" in raw_task
        subtasks = [
            Subtask(
                id="s1",
                description="Analyze the GAIA question and dispatch specialist work.",
                required_role="Coordinator Agent",
                required_functions=["task_planning"],
                dependencies=[],
            )
        ]
        if has_file:
            subtasks.append(
                Subtask(
                    id=f"s{len(subtasks) + 1}",
                    description="Inspect the attached file and extract relevant facts.",
                    required_role="File Agent",
                    required_functions=["file_analysis"],
                    dependencies=["s1"],
                )
            )
        subtasks.append(
            Subtask(
                id=f"s{len(subtasks) + 1}",
                description="Search or verify external facts needed by the GAIA question.",
                required_role="Web Agent",
                required_functions=["web_search"],
                dependencies=["s1"],
            )
        )
        subtasks.append(
            Subtask(
                id=f"s{len(subtasks) + 1}",
                description="Synthesize findings into a concise FINAL ANSWER.",
                required_role="Writing Agent",
                required_functions=["final_answer"],
                dependencies=[subtask.id for subtask in subtasks],
            )
        )
        return TaskSpec(
            task_id=task_id,
            raw_task=raw_task,
            subtasks=subtasks,
            required_roles=sorted({item.required_role for item in subtasks}),
            required_functions=sorted({fn for item in subtasks for fn in item.required_functions}),
            metadata={"decomposition_source": "gaia_dag_template"},
        )

    def _extract_task_id(self, raw_task: str) -> str:
        match = re.search(r"Task ID: ([^\n]+)", raw_task)
        return match.group(1).strip() if match else "gaia_unknown_task"


class GaiaAnswerEvaluator(Evaluator):
    """Validate GAIA trajectories against the dataset's supplied final answer."""

    def __init__(self, gold_answers: dict[str, str]) -> None:
        self.gold_answers = gold_answers

    def evaluate(self, trajectory: Trajectory) -> Evaluation:
        gold = self.gold_answers.get(trajectory.task_id, "")
        predicted = self._extract_final_answer(trajectory.final_result) or trajectory.final_result
        correct = bool(self._normalize(gold)) and self._normalize(predicted) == self._normalize(gold)
        score = 1.0 if correct else 0.0
        return Evaluation(
            task_id=trajectory.task_id,
            task_score=score,
            subtask_scores={call.subtask_id: score for call in trajectory.skill_calls},
            failure_analysis=[] if correct else ["gaia_final_answer_mismatch"],
            feedback_available=True,
            feedback_source="gaia_gold_answer",
        )

    def _extract_final_answer(self, predicted: str) -> str:
        matches = re.findall(r"FINAL ANSWER:\s*(.+)", predicted, flags=re.IGNORECASE)
        return matches[-1].strip() if matches else ""

    def _normalize(self, value: str) -> str:
        return re.sub(r"[^a-z0-9]+", "", str(value).lower())


class GaiaExperimentRunner:
    def __init__(
        self,
        *,
        bank_dir: str | Path = "runs/gaia/banks",
        output_dir: str | Path = "runs/gaia",
        model_name: str = "qwen",
        real_llm: bool = False,
        llm_provider: str = "config",
        agent_pool_root: str | Path = "data/agents/gaia",
    ) -> None:
        self.bank_store = BankStore(bank_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.model_name = model_name
        self.real_llm = real_llm
        self.llm_provider = llm_provider
        self.agent_pool_root = Path(agent_pool_root)

    def build_pipeline(self, tasks: list[GaiaTask] | None = None) -> CoEvolutionPipeline:
        llm_client = build_llm_client(provider=self.llm_provider) if self.real_llm else None
        pipeline = CoEvolutionPipeline(
            agents=self.build_agents(),
            seed_skills=self.build_seed_skills(),
            output_dir=self.output_dir / "trajectories",
            decomposer=GaiaTaskDecomposer(llm_client=llm_client),
            llm_client=llm_client,
            file_tool=FileTool(Path(".")),
            web_tool=WebTool(),
        )
        pipeline.evaluator = GaiaAnswerEvaluator({task.task_id: task.final_answer for task in tasks or []})
        if self.bank_store.exists():
            self.bank_store.load(
                private_bank=pipeline.private_bank,
                shared_bank=pipeline.shared_bank,
                failure_bank=pipeline.failure_bank,
                collaboration_updater=pipeline.collaboration_updater,
            )
        return pipeline

    def train(self, tasks: list[GaiaTask], limit: int | None = None) -> dict[str, float]:
        selected = tasks[:limit]
        pipeline = self.build_pipeline(selected)
        rows = []
        for task in selected:
            result = pipeline.run_task(self._task_prompt(task), task_type=f"gaia_level_{task.level}", update=True)
            rows.append(self._result_row(task, result, split="train"))
            self.bank_store.save(
                private_bank=pipeline.private_bank,
                shared_bank=pipeline.shared_bank,
                failure_bank=pipeline.failure_bank,
                collaboration_updater=pipeline.collaboration_updater,
            )
        self._write_rows("train_results.jsonl", rows)
        return self._summary(rows)

    def test(self, tasks: list[GaiaTask], limit: int | None = None) -> dict[str, float]:
        selected = tasks[:limit]
        pipeline = self.build_pipeline(selected)
        rows = []
        for task in selected:
            result = pipeline.run_task(self._task_prompt(task), task_type=f"gaia_level_{task.level}", update=False)
            rows.append(self._result_row(task, result, split="test"))
        self._write_rows("test_results.jsonl", rows)
        return self._summary(rows)

    def compare_team_templates(
        self,
        tasks: list[GaiaTask],
        limit: int | None = None,
        split: str = "dev",
    ) -> dict[str, float]:
        """Paired frozen-bank evaluation of templates against fallback role assignment."""
        selected = tasks[:limit]
        pipeline = self.build_pipeline(selected)
        rows: list[dict[str, object]] = []
        for task in selected:
            task_type = f"gaia_level_{task.level}"
            template_result = pipeline.run_task(
                self._task_prompt(task),
                task_type=task_type,
                update=False,
                use_team_templates=True,
            )
            fallback_result = pipeline.run_task(
                self._task_prompt(task),
                task_type=task_type,
                update=False,
                use_team_templates=False,
            )
            template_score = float(template_result["evaluation"].task_score)
            fallback_score = float(fallback_result["evaluation"].task_score)
            rows.append(
                {
                    "split": split,
                    "task_id": task.task_id,
                    "level": task.level,
                    "template_score": template_score,
                    "fallback_score": fallback_score,
                    "score_delta": template_score - fallback_score,
                    "template_win": template_score > fallback_score,
                    "tie": template_score == fallback_score,
                    "template_assignment": template_result["assignment_metadata"],
                    "fallback_assignment": fallback_result["assignment_metadata"],
                }
            )
        self._write_rows(f"{split}_team_template_ab.jsonl", rows)
        return self._paired_summary(rows)

    def build_agents(self) -> list[Agent]:
        pool_root = self.agent_pool_root
        return [
            self._agent_from_pool(pool_root, "plan_agent", "Coordinator Agent"),
            self._agent_from_pool(pool_root, "file_agent", "File Agent"),
            self._agent_from_pool(pool_root, "web_agent", "Web Agent"),
            self._agent_from_pool(pool_root, "answer_agent", "Writing Agent"),
        ]

    def build_seed_skills(self) -> list[Skill]:
        return [
            Skill("gaia_task_planning", "GAIA Task Planning", "shared", ["task_planning"], "Plan specialist routing."),
            Skill("gaia_file_analysis", "GAIA File Analysis", "shared", ["file_analysis"], "Extract exact facts from attached files."),
            Skill("gaia_web_search", "GAIA Web Search", "shared", ["web_search"], "Search and verify external facts with sources."),
            Skill("gaia_final_answer", "GAIA Final Answer", "shared", ["final_answer"], "Synthesize concise GAIA final answers."),
        ]

    def _agent_from_pool(self, pool_root: Path, name: str, role: str) -> Agent:
        prompt_path = pool_root / name / "prompt.md"
        profile = prompt_path.read_text(encoding="utf-8") if prompt_path.exists() else role
        return Agent(
            id=name,
            role=role,
            profile=profile,
            memory={"model": self.model_name, "source_pool": str(pool_root)},
        )

    def _task_prompt(self, task: GaiaTask) -> str:
        return f"Task ID: {task.task_id}\n{task.to_prompt()}"

    def _result_row(self, task: GaiaTask, result: dict[str, object], split: str) -> dict[str, object]:
        evaluation = result["evaluation"]
        trajectory = result["trajectory"]
        skill_evolution = result["skill_evolution"]
        final_result = trajectory.final_result
        final_answer = self._extract_final_answer(final_result)
        return {
            "split": split,
            "task_id": task.task_id,
            "level": task.level,
            "file_name": task.file_name,
            "gold": task.final_answer,
            "predicted_text": final_result,
            "final_answer": final_answer,
            "exact_match": self._normalized_exact_match(final_answer or final_result, task.final_answer),
            "task_score": evaluation.task_score,
            "selected_skills": [
                {
                    "agent_id": call.agent_id,
                    "subtask_id": call.subtask_id,
                    "skill_id": call.skill_id,
                }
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

    def _normalized_exact_match(self, predicted: str, gold: str) -> bool:
        return self._normalize(gold) != "" and self._normalize(gold) == self._normalize(predicted)

    def _extract_final_answer(self, predicted: str) -> str:
        matches = re.findall(r"FINAL ANSWER:\s*(.+)", predicted, flags=re.IGNORECASE)
        return matches[-1].strip() if matches else ""

    def _normalize(self, value: str) -> str:
        return re.sub(r"[^a-z0-9]+", "", str(value).lower())

    def _write_rows(self, filename: str, rows: list[dict[str, object]]) -> None:
        store = JsonlStore(self.output_dir / filename)
        for row in rows:
            store.append(row)

    def _summary(self, rows: list[dict[str, object]]) -> dict[str, float]:
        if not rows:
            return {"num_tasks": 0.0, "avg_task_score": 0.0, "exact_match": 0.0}
        return {
            "num_tasks": float(len(rows)),
            "avg_task_score": sum(float(row["task_score"]) for row in rows) / len(rows),
            "exact_match": sum(1.0 for row in rows if row["exact_match"]) / len(rows),
        }

    def _paired_summary(self, rows: list[dict[str, object]]) -> dict[str, float]:
        if not rows:
            return {"num_tasks": 0.0, "mean_score_delta": 0.0, "template_win_rate": 0.0}
        return {
            "num_tasks": float(len(rows)),
            "mean_score_delta": sum(float(row["score_delta"]) for row in rows) / len(rows),
            "template_win_rate": sum(1.0 for row in rows if row["template_win"]) / len(rows),
        }
