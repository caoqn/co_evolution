from __future__ import annotations

import json

from co_evolution.execution.executor import Executor
from co_evolution.planning.decomposer import TaskDecomposer
from co_evolution.planning.planner import DAGPlanner
from co_evolution.schemas import Agent, CollaborationMemory
from co_evolution.skills.private_bank import PrivateSkillBank
from co_evolution.skills.retriever import SkillRetriever
from co_evolution.skills.shared_bank import SharedSkillBank


class JsonLLM:
    def __init__(self, payload: dict) -> None:
        self.payload = payload

    def chat(self, messages, *, temperature=0.2, max_tokens=1024) -> str:
        return json.dumps(self.payload)


def test_llm_decomposer_builds_valid_dependency_dag() -> None:
    decomposer = TaskDecomposer(
        JsonLLM(
            {
                "subtasks": [
                    {"id": "s3", "description": "Synthesize the findings.", "required_role": "Writing Agent", "required_functions": ["write"], "dependencies": ["s1", "s2"]},
                    {"id": "s1", "description": "Research source A.", "required_role": "Research Agent", "required_functions": ["research"], "dependencies": []},
                    {"id": "s2", "description": "Research source B.", "required_role": "Research Agent", "required_functions": ["research"], "dependencies": []},
                ]
            }
        )
    )
    decomposer.set_available_roles(["Research Agent", "Writing Agent"])

    task_spec = decomposer.decompose("Research two sources and write a synthesis.")

    assert task_spec.metadata["decomposition_source"] == "llm"
    assert task_spec.subtasks[0].id == "s3"
    assert task_spec.subtasks[0].dependencies == ["s1", "s2"]


def test_dag_planner_preserves_parallel_work_and_merges_all_dependencies() -> None:
    decomposer = TaskDecomposer(
        JsonLLM(
            {
                "subtasks": [
                    {"id": "s3", "description": "Synthesize findings.", "required_role": "Writing Agent", "required_functions": ["write"], "dependencies": ["s1", "s2"]},
                    {"id": "s1", "description": "Research A.", "required_role": "Research Agent", "required_functions": ["research"], "dependencies": []},
                    {"id": "s2", "description": "Research B.", "required_role": "Research Agent", "required_functions": ["research"], "dependencies": []},
                ]
            }
        )
    )
    decomposer.set_available_roles(["Research Agent", "Writing Agent"])
    task_spec = decomposer.decompose("Research and synthesize.")
    agents = [
        Agent("research_a", "Research Agent", "research"),
        Agent("research_b", "Research Agent", "research"),
        Agent("writer", "Writing Agent", "writer"),
    ]
    memory = CollaborationMemory(
        "demo",
        metadata={
            "protocol_graph": {
                "a_to_writer": {"protocol_id": "a_to_writer", "from_agent": "research_a", "to_agent": "writer", "instruction": "Provide source A.", "payload_schema": {}, "status": "active", "successful_task_ids": ["one", "two"]},
                "b_to_writer": {"protocol_id": "b_to_writer", "from_agent": "research_b", "to_agent": "writer", "instruction": "Provide source B.", "payload_schema": {}, "status": "active", "successful_task_ids": ["one", "two"]},
            }
        },
    )
    plan = DAGPlanner().build(
        task_spec,
        {"s1": "research_a", "s2": "research_b", "s3": "writer"},
        agents,
        SkillRetriever(PrivateSkillBank(), SharedSkillBank()),
        memory,
    )

    assert [step.subtask_id for step in plan.steps] == ["s1", "s2", "s3"]
    assert plan.metadata["execution_layers"] == [["s1", "s2"], ["s3"]]
    final_step = plan.steps[-1]
    assert final_step.dependency == ["artifact_s1", "artifact_s2"]
    assert {item["protocol_id"] for item in final_step.handoff_protocols} == {"a_to_writer", "b_to_writer"}

    trajectory = Executor(agents, []).run(task_spec, plan)
    final_context = trajectory.skill_calls[-1].input_text
    assert "[artifact_s1]" in final_context
    assert "[artifact_s2]" in final_context
    assert len(trajectory.protocol_events) == 2
