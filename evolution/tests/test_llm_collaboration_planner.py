from __future__ import annotations

import json

from co_evolution.planning.planner import LLMCollaborationPlanner
from co_evolution.schemas import Agent, Skill, Subtask, TaskSpec
from co_evolution.skills.private_bank import PrivateSkillBank
from co_evolution.skills.retriever import SkillRetriever
from co_evolution.skills.shared_bank import SharedSkillBank


class JsonLLM:
    def __init__(self, payload: dict) -> None:
        self.payload = payload

    def chat(self, messages, *, temperature=0.1, max_tokens=1200) -> str:
        return json.dumps(self.payload)


def _fixture():
    task_spec = TaskSpec(
        "task", "Research two sources and synthesize an answer.",
        [
            Subtask("s1", "Research source A.", "Research Agent", ["research_a"]),
            Subtask("s2", "Research source B.", "Research Agent", ["research_b"], ["s1"]),
            Subtask("s3", "Synthesize both sources.", "Writing Agent", ["synthesis"], ["s2"]),
        ],
    )
    agents = [Agent("researcher", "Research Agent", "research"), Agent("writer", "Writing Agent", "writer")]
    skills = [
        Skill("skill_a", "Research A", "shared", ["research_a"], "Research source A."),
        Skill("skill_b", "Research B", "shared", ["research_b"], "Research source B."),
        Skill("skill_s", "Synthesis", "shared", ["synthesis"], "Synthesize evidence."),
    ]
    assignments = {"s1": "researcher", "s2": "researcher", "s3": "writer"}
    return task_spec, agents, assignments, SkillRetriever(PrivateSkillBank(), SharedSkillBank(skills))


def test_llm_collaboration_planner_refines_dag_and_skill_bindings() -> None:
    task_spec, agents, assignments, retriever = _fixture()
    planner = LLMCollaborationPlanner(
        JsonLLM(
            {
                "steps": [
                    {"subtask_id": "s1", "agent_id": "researcher", "skill_id": "skill_a", "dependencies": [], "rationale": "Independent source."},
                    {"subtask_id": "s2", "agent_id": "researcher", "skill_id": "skill_b", "dependencies": [], "rationale": "Can be researched independently."},
                    {"subtask_id": "s3", "agent_id": "writer", "skill_id": "skill_s", "dependencies": ["s1", "s2"], "rationale": "Needs both sources."},
                ]
            }
        )
    )

    plan = planner.build(task_spec, assignments, agents, retriever)

    assert plan.metadata["planner_source"] == "llm_collaboration_planner"
    assert plan.metadata["execution_layers"] == [["s1", "s2"], ["s3"]]
    assert [step.skill_id for step in plan.steps] == ["skill_a", "skill_b", "skill_s"]
    assert task_spec.metadata["original_dependencies"] == {"s1": [], "s2": ["s1"], "s3": ["s2"]}


def test_invalid_llm_collaboration_plan_falls_back_without_mutating_task_spec() -> None:
    task_spec, agents, assignments, retriever = _fixture()
    planner = LLMCollaborationPlanner(
        JsonLLM(
            {
                "steps": [
                    {"subtask_id": "s1", "agent_id": "writer", "skill_id": None, "dependencies": [], "rationale": "Invalid reassignment."},
                    {"subtask_id": "s2", "agent_id": "researcher", "skill_id": "skill_b", "dependencies": [], "rationale": ""},
                    {"subtask_id": "s3", "agent_id": "writer", "skill_id": "skill_s", "dependencies": ["s1", "s2"], "rationale": ""},
                ]
            }
        )
    )

    plan = planner.build(task_spec, assignments, agents, retriever)

    assert plan.metadata["planner_source"] == "deterministic_fallback"
    assert task_spec.subtasks[1].dependencies == ["s1"]
