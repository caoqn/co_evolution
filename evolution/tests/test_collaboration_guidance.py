from __future__ import annotations

from co_evolution.evolution.collaboration_updater import CollaborationUpdater
from co_evolution.evolution.collaboration_reflection import (
    CollaborationReflection,
    ProtocolReflection,
    TeamTemplateReflection,
)
from co_evolution.execution.executor import Executor
from co_evolution.planning.planner import SequentialPlanner
from co_evolution.planning.role_assigner import RoleAssigner
from co_evolution.schemas import Agent, CollaborationMemory, Evaluation, Plan, PlanStep, Subtask, TaskSpec, Trajectory
from co_evolution.skills.private_bank import PrivateSkillBank
from co_evolution.skills.retriever import SkillRetriever
from co_evolution.skills.shared_bank import SharedSkillBank


def _evaluation(task_id: str, score: float = 0.9) -> Evaluation:
    return Evaluation(task_id=task_id, task_score=score, subtask_scores={}, feedback_available=True, feedback_source="test")


def test_team_template_prior_guides_role_assignment() -> None:
    agents = [
        Agent(id="agent_a", role="Research Agent", profile="A"),
        Agent(id="agent_b", role="Research Agent", profile="B"),
    ]
    task_spec = TaskSpec("task", "research", [Subtask("s1", "research facts", "Research Agent", ["research"])])
    memory = CollaborationMemory(
        task_type="demo",
        metadata={
            "team_templates": [
                {
                    "template_id": "research_pair",
                    "role_slots": [{"role": "Research Agent", "count": 1}],
                    "preferred_agents_by_role": {"Research Agent": ["agent_b"]},
                    "status": "active",
                    "successful_task_ids": ["one", "two"],
                }
            ]
        },
    )

    assigner = RoleAssigner()
    assignments = assigner.assign(task_spec, agents, memory)

    assert assignments["s1"] == "agent_b"
    assert assigner.last_metadata["used_template_prior"] is True


def test_role_assignment_falls_back_when_template_role_mismatches() -> None:
    agents = [
        Agent(id="writer", role="Writing Agent", profile="writer"),
        Agent(id="researcher", role="Research Agent", profile="researcher"),
    ]
    task_spec = TaskSpec("task", "research", [Subtask("s1", "research facts", "Research Agent", ["research"])])
    memory = CollaborationMemory(
        task_type="demo",
        metadata={
            "team_templates": [
                {
                    "template_id": "wrong",
                    "role_slots": [{"role": "Writing Agent", "count": 1}],
                    "preferred_agents_by_role": {"Writing Agent": ["writer"]},
                    "status": "active",
                }
            ]
        },
    )

    assert RoleAssigner().assign(task_spec, agents, memory)["s1"] == "researcher"


def test_active_protocol_enters_plan_and_executor_context() -> None:
    agents = [
        Agent(id="planner", role="Planning Agent", profile="planner"),
        Agent(id="writer", role="Writing Agent", profile="writer"),
    ]
    task_spec = TaskSpec(
        "task",
        "plan then write",
        [
            Subtask("s1", "plan", "Planning Agent", ["planning"]),
            Subtask("s2", "write", "Writing Agent", ["writing"], dependencies=["s1"]),
        ],
    )
    memory = CollaborationMemory(
        task_type="demo",
        metadata={
            "protocol_graph": {
                "plan_to_write": {
                    "protocol_id": "plan_to_write",
                    "from_agent": "planner",
                    "to_agent": "writer",
                    "instruction": "Pass concise verified facts.",
                    "payload_schema": {"required_fields": ["artifact", "summary"]},
                    "status": "active",
                    "successful_task_ids": ["one", "two"],
                }
            }
        },
    )
    plan = SequentialPlanner().build(
        task_spec,
        {"s1": "planner", "s2": "writer"},
        agents,
        SkillRetriever(PrivateSkillBank(), SharedSkillBank()),
        collaboration_memory=memory,
    )

    assert plan.steps[1].protocol_id == "plan_to_write"
    assert plan.steps[1].handoff_instruction == "Pass concise verified facts."
    trajectory = Executor(agents, []).run(task_spec, plan)
    assert "Pass concise verified facts." in trajectory.skill_calls[1].input_text
    assert trajectory.protocol_events[0]["from_agent"] == "planner"
    assert trajectory.protocol_events[0]["payload_schema"]["required_fields"] == ["artifact", "summary"]


def test_team_template_does_not_control_execution_order() -> None:
    agents = [
        Agent(id="a", role="Role A", profile="A"),
        Agent(id="b", role="Role B", profile="B"),
        Agent(id="c", role="Role C", profile="C"),
    ]
    task_spec = TaskSpec(
        "task",
        "demo",
        [Subtask("s1", "A", "Role A", ["a"]), Subtask("s2", "B", "Role B", ["b"]), Subtask("s3", "C", "Role C", ["c"])],
    )
    memory = CollaborationMemory(
        task_type="demo",
        metadata={
            "team_templates": [
                {
                    "template_id": "a_c_b",
                    "role_slots": [
                        {"role": "Role A", "count": 1},
                        {"role": "Role B", "count": 1},
                        {"role": "Role C", "count": 1},
                    ],
                    "preferred_agents_by_role": {"Role A": ["a"], "Role B": ["b"], "Role C": ["c"]},
                    "status": "active",
                    "successful_task_ids": ["one", "two"],
                }
            ]
        },
    )
    plan = SequentialPlanner().build(
        task_spec,
        {"s1": "a", "s2": "b", "s3": "c"},
        agents,
        SkillRetriever(PrivateSkillBank(), SharedSkillBank()),
        collaboration_memory=memory,
    )

    assert [step.subtask_id for step in plan.steps] == ["s1", "s2", "s3"]
    assert plan.metadata["plan_order_source"] == "subtask_dependencies"


def test_protocol_and_template_activate_after_repeated_success() -> None:
    updater = CollaborationUpdater()
    agents = [Agent("a", "Translation Agent", "A"), Agent("b", "Verification Agent", "B")]
    plan = Plan(
        task_id="task",
        steps=[
            PlanStep(1, "s1", "a", None, None, "artifact_s1"),
            PlanStep(2, "s2", "b", None, "artifact_s1", "artifact_s2", protocol_id="proto_a_to_b"),
        ],
    )
    memory = updater.update(
        "English Translation Understanding",
        plan,
        Trajectory(task_id="proposal"),
        _evaluation("proposal"),
        agents=agents,
        reflection=CollaborationReflection(
            protocol_updates=[
                ProtocolReflection(
                    "create", "a", "b", "The verifier needs source text and unresolved ambiguities.",
                    {"observation": "Verification required the upstream source."},
                    {"instruction": "Send source text, translation, and unresolved ambiguities.", "payload_schema": {"required_fields": ["artifact", "summary"]}},
                )
            ],
            team_template_update=TeamTemplateReflection(
                action="create",
                reason="Translation followed by verification covered this task type.",
                applicability={"task_types": ["English Translation Understanding"], "role_match": "exact"},
                role_slots=[{"role": "Translation Agent", "count": 1}, {"role": "Verification Agent", "count": 1}],
                preferred_agents_by_role={"Translation Agent": ["a"], "Verification Agent": ["b"]},
                evidence={"observation": "Both roles were needed."},
            ),
        ),
    )
    protocol = next(iter(memory.metadata["protocol_graph"].values()))
    template = memory.metadata["team_templates"][0]
    plan.metadata["assignment_metadata"] = {"selected_template_id": template["template_id"]}
    for task_id in ["task1", "task2"]:
        memory = updater.update(
            "English Translation Understanding", plan,
            Trajectory(task_id=task_id, protocol_events=[{"protocol_id": protocol["protocol_id"]}]),
            _evaluation(task_id), agents=agents,
        )

    protocol = memory.metadata["protocol_graph"][protocol["protocol_id"]]
    template = next(item for item in memory.metadata["team_templates"] if item["template_id"] == template["template_id"])
    assert protocol["status"] == "active"
    assert protocol["successful_task_ids"] == ["task1", "task2"]
    assert template["status"] == "active"
    assert template["role_slots"] == [
        {"role": "Translation Agent", "count": 1},
        {"role": "Verification Agent", "count": 1},
    ]
    assert template["preferred_agents_by_role"] == {
        "Translation Agent": ["a"],
        "Verification Agent": ["b"],
    }
    assert template["template_id"].startswith("tpl_english_translation_understanding_")


def test_collaboration_bank_does_not_change_without_collaboration_reflection() -> None:
    updater = CollaborationUpdater()
    agents = [Agent("a", "Research Agent", "A"), Agent("b", "Writing Agent", "B")]
    plan = Plan("task", [PlanStep(1, "s1", "a", None, None, "artifact_s1"), PlanStep(2, "s2", "b", None, "artifact_s1", "artifact_s2")])
    memory = updater.update(
        "research_write",
        plan,
        Trajectory("task", protocol_events=[{"from_agent": "a", "to_agent": "b", "instruction": "Pass facts."}]),
        _evaluation("task"),
        agents=agents,
    )

    assert memory.metadata["protocol_graph"] == {}
    assert memory.metadata["team_templates"] == []


def test_refine_keeps_active_assets_until_candidate_probe_succeeds() -> None:
    updater = CollaborationUpdater()
    active_protocol = {
        "protocol_id": "proto_active", "from_agent": "a", "to_agent": "b", "instruction": "Send a summary.",
        "payload_schema": {}, "status": "active", "successful_task_ids": ["old1", "old2"], "failed_task_ids": [], "version": 1,
    }
    template_applicability = {"task_types": ["demo"], "required_functions_all": [], "keywords_any": [], "min_subtasks": 1, "max_subtasks": 99, "role_match": "exact"}
    template_slots = [{"role": "Role A", "count": 1}, {"role": "Role B", "count": 1}]
    template_preferences = {"Role A": ["a"], "Role B": ["b"]}
    active_template = {
        "template_id": "tpl_active", "key": updater._team_template_key(template_applicability, template_slots, template_preferences), "applicability": template_applicability, "role_slots": template_slots,
        "preferred_agents_by_role": template_preferences, "status": "active", "successful_task_ids": ["old1", "old2"], "failed_task_ids": [], "version": 1,
    }
    updater.memories["demo"] = CollaborationMemory("demo", {"protocol_graph": {"proto_active": active_protocol}, "team_templates": [active_template]})
    plan = Plan("proposal", [PlanStep(1, "s1", "a", None, None, "artifact_s1")])
    memory = updater.update(
        "demo", plan, Trajectory("proposal"), _evaluation("proposal"),
        agents=[Agent("a", "Role A", "A"), Agent("b", "Role B", "B")],
        reflection=CollaborationReflection(
            protocol_updates=[ProtocolReflection("refine", "a", "b", "Need source details.", {"trace": "x"}, {"instruction": "Send summary and sources."})],
            team_template_update=TeamTemplateReflection(
                action="refine", reason="Prefer b for verification.", applicability=template_applicability,
                role_slots=active_template["role_slots"], preferred_agents_by_role=active_template["preferred_agents_by_role"], evidence={"trace": "x"},
            ),
        ),
    )
    protocol_candidate = next(item for item in memory.metadata["protocol_graph"].values() if item["status"] == "candidate")
    template_candidate = next(item for item in memory.metadata["team_templates"] if item["status"] == "candidate")
    assert memory.metadata["protocol_graph"]["proto_active"]["instruction"] == "Send a summary."
    assert next(item for item in memory.metadata["team_templates"] if item["template_id"] == "tpl_active")["status"] == "active"

    plan.metadata["assignment_metadata"] = {"selected_template_id": template_candidate["template_id"]}
    for task_id in ["probe1", "probe2"]:
        memory = updater.update("demo", plan, Trajectory(task_id, protocol_events=[{"protocol_id": protocol_candidate["protocol_id"]}]), _evaluation(task_id))

    assert memory.metadata["protocol_graph"][protocol_candidate["protocol_id"]]["status"] == "active"
    assert memory.metadata["protocol_graph"]["proto_active"]["status"] == "deprecated"
    assert next(item for item in memory.metadata["team_templates"] if item["template_id"] == template_candidate["template_id"])["status"] == "active"
    assert next(item for item in memory.metadata["team_templates"] if item["template_id"] == "tpl_active")["status"] == "deprecated"


def test_role_composition_template_guides_assignment_without_plan_rules() -> None:
    agents = [
        Agent(id="research_a", role="Research Agent", profile="A"),
        Agent(id="research_b", role="Research Agent", profile="B"),
        Agent(id="writer", role="Writing Agent", profile="writer"),
    ]
    task_spec = TaskSpec(
        "task",
        "research then write",
        [Subtask("s1", "research", "Research Agent", ["research"]), Subtask("s2", "write", "Writing Agent", ["writing"])],
    )
    memory = CollaborationMemory(
        task_type="demo",
        metadata={
            "team_templates": [
                {
                    "template_id": "research_write",
                    "role_slots": [{"role": "Research Agent", "count": 1}, {"role": "Writing Agent", "count": 1}],
                    "preferred_agents_by_role": {"Research Agent": ["research_b"], "Writing Agent": ["writer"]},
                    "status": "active",
                    "successful_task_ids": ["one", "two"],
                }
            ]
        },
    )

    assignments = RoleAssigner().assign(task_spec, agents, memory)

    assert assignments == {"s1": "research_b", "s2": "writer"}
