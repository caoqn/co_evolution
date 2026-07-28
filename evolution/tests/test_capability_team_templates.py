from __future__ import annotations

import tempfile
from pathlib import Path

from co_evolution.experiments.appworld import AppWorldExperimentRunner
from co_evolution.planning.role_assigner import RoleAssigner
from co_evolution.schemas import Agent, CollaborationMemory, Subtask, TaskSpec


class NullLLM:
    def chat(self, messages, *, temperature=0.2, max_tokens=1024) -> str:
        return "{}"


def test_capability_template_selects_specialized_agents() -> None:
    agents = [
        Agent("planner", "Task Planner", "plan"),
        Agent("docs", "API Navigator", "docs"),
        Agent("state", "API Navigator", "state"),
        Agent("query", "App Executor", "query"),
        Agent("transaction", "App Executor", "transaction"),
        Agent("evidence", "State Verifier", "evidence"),
        Agent("failure", "State Verifier", "failure"),
    ]
    task = TaskSpec(
        "task", "Find the user's saved playlist.",
        [
            Subtask("plan", "Plan the query.", "Task Planner", ["planning"]),
            Subtask("navigate", "Inspect API docs.", "API Navigator", ["api_docs"], ["plan"]),
            Subtask("execute", "Read playlist data.", "App Executor", ["query"], ["navigate"]),
            Subtask("verify", "Verify evidence.", "State Verifier", ["verify"], ["execute"]),
        ],
    )
    template = {
        "template_id": "query_team",
        "status": "active",
        "applicability": {"task_types": ["appworld"], "required_functions_all": ["query"], "keywords_any": ["find"], "role_match": "exact"},
        "role_slots": [
            {"role": "Task Planner", "count": 1}, {"role": "API Navigator", "count": 1},
            {"role": "App Executor", "count": 1}, {"role": "State Verifier", "count": 1},
        ],
        "capability_to_roles": {"planning": "Task Planner", "api_docs": "API Navigator", "query": "App Executor", "verify": "State Verifier"},
        "preferred_agents_by_role": {"Task Planner": ["planner"], "API Navigator": ["docs"], "App Executor": ["query"], "State Verifier": ["evidence"]},
        "successful_task_ids": [],
    }
    assigner = RoleAssigner()
    assignments = assigner.assign(task, agents, CollaborationMemory("appworld", {"team_templates": [template]}))

    assert assignments == {"plan": "planner", "navigate": "docs", "execute": "query", "verify": "evidence"}
    assert assigner.last_metadata["selected_template_id"] == "query_team"
    assert assigner.last_metadata["template_assignments"][2]["effective_role"] == "App Executor"


def test_capability_routing_can_override_a_decomposer_role_hint() -> None:
    agents = [
        Agent("generalist", "Generalist", "general"),
        Agent("researcher", "Research Agent", "research"),
    ]
    task = TaskSpec(
        "task", "Collect evidence.",
        [Subtask("evidence", "Collect source evidence.", "Generalist", ["evidence_extraction"])],
    )
    template = {
        "template_id": "evidence_team", "status": "active",
        "applicability": {"task_types": ["general"], "required_functions_all": ["evidence_extraction"], "role_match": "exact"},
        "role_slots": [{"role": "Research Agent", "count": 1}],
        "capability_to_roles": {"evidence_extraction": "Research Agent"},
        "preferred_agents_by_role": {"Research Agent": ["researcher"]},
        "successful_task_ids": [],
    }
    assignments = RoleAssigner().assign(task, agents, CollaborationMemory("general", {"team_templates": [template]}))

    assert assignments == {"evidence": "researcher"}


def test_appworld_bootstraps_competing_specialist_templates() -> None:
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        runner = AppWorldExperimentRunner(
            output_dir=root / "runs", bank_dir=root / "banks", llm_client=NullLLM()
        )
        pipeline = runner.build_pipeline()
        templates = pipeline.collaboration_updater.memories["appworld"].metadata["team_templates"]

    assert {item["template_id"] for item in templates} == {
        "tpl_appworld_query_v1",
        "tpl_appworld_mutation_v1",
        "tpl_appworld_cross_app_v1",
        "tpl_appworld_batch_v1",
    }
    assert len([agent for agent in pipeline.agents if agent.role == "Task Planner"]) == 2
    assert len([agent for agent in pipeline.agents if agent.role == "API Navigator"]) == 3
    assert len([agent for agent in pipeline.agents if agent.role == "App Executor"]) == 3
    assert len([agent for agent in pipeline.agents if agent.role == "State Verifier"]) == 3
    graph = pipeline.collaboration_updater.memories["appworld"].metadata["protocol_graph"]
    assert len([rule for rule in graph.values() if rule.get("status") == "active_seed"]) == 5
    assert all(rule.get("enforcement") == "soft" for rule in graph.values())
