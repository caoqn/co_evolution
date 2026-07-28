from __future__ import annotations

from co_evolution.evaluation.evaluator import Evaluator
from co_evolution.evolution.collaboration_reflection import CollaborationReflection, ProtocolReflection
from co_evolution.evolution.collaboration_updater import CollaborationUpdater
from co_evolution.experiments.gaia import GaiaAnswerEvaluator
from co_evolution.schemas import Agent, Plan, PlanStep, Trajectory


def test_default_evaluator_never_infers_success_from_text() -> None:
    evaluation = Evaluator().evaluate(Trajectory("task", final_result="A plausible answer"))

    assert evaluation.task_score == 0.0
    assert evaluation.feedback_available is False
    assert evaluation.feedback_source == "unverified"


def test_gaia_evaluator_uses_gold_final_answer() -> None:
    evaluator = GaiaAnswerEvaluator({"task": "42"})

    correct = evaluator.evaluate(Trajectory("task", final_result="Reasoning\nFINAL ANSWER: 42"))
    wrong = evaluator.evaluate(Trajectory("task", final_result="FINAL ANSWER: 41"))

    assert correct.task_score == 1.0
    assert correct.feedback_available is True
    assert wrong.task_score == 0.0
    assert wrong.failure_analysis == ["gaia_final_answer_mismatch"]


def test_unverified_collaboration_suggestion_stays_pending() -> None:
    updater = CollaborationUpdater()
    plan = Plan("task", [PlanStep(1, "s1", "a", None, None, "artifact_s1")])
    memory = updater.update(
        "demo",
        plan,
        Trajectory("task"),
        Evaluator().evaluate(Trajectory("task")),
        agents=[Agent("a", "Role A", "A"), Agent("b", "Role B", "B")],
        reflection=CollaborationReflection(
            protocol_updates=[ProtocolReflection("create", "a", "b", "Need a clearer handoff.", {"trace": "x"}, {})]
        ),
    )

    protocol = next(iter(memory.metadata["protocol_graph"].values()))
    assert protocol["status"] == "candidate"
    assert protocol["successful_task_ids"] == []
    assert protocol["failed_task_ids"] == []
    assert protocol["pending_validation"] is True
