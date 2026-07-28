from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from co_evolution.evolution.collaboration_updater import CollaborationUpdater
from co_evolution.evolution.probe_validator import ProbeValidator
from co_evolution.evolution.self_experience_adapter import SelfExperienceAdapter
from co_evolution.evolution.skill_updater import SkillUpdater
from co_evolution.execution.executor import Executor
from co_evolution.planning.planner import DAGPlanner
from co_evolution.schemas import (
    Agent,
    Evaluation,
    Skill,
    SkillCall,
    SkillEditProposal,
    SkillEvolutionRecord,
    Subtask,
    TaskSpec,
    Trajectory,
)
from co_evolution.skills.failure_bank import FailurePatternBank
from co_evolution.skills.private_bank import PrivateSkillBank
from co_evolution.skills.retriever import SkillRetriever
from co_evolution.skills.reviewer import SkillReviewer
from co_evolution.skills.shared_bank import SharedSkillBank
from co_evolution.storage.bank_store import BankStore


class CandidateReflectionProvider:
    """Deterministic self-experience used to exercise the full skill lifecycle."""

    def reflect(self, call: SkillCall, trajectory: Trajectory, skill: object) -> dict[str, object]:
        return {
            "action": "create",
            "issue_type": "successful_uncovered_behavior",
            "reason": "The source-backed extraction procedure produced a correct answer.",
            "evidence": {"task_id": trajectory.task_id, "result": "externally verified"},
            "applicability": {
                "role": "Research Agent",
                "task_type": "literature_research",
                "preconditions": ["source_material_available"],
            },
            "patch": {"add": {}},
            "candidate_skill": {
                "name": "Extract source-backed evidence",
                "trigger": ["evidence_extraction"],
                "applicability": {
                    "role": "Research Agent",
                    "task_type": "literature_research",
                    "preconditions": ["source_material_available"],
                },
                "procedure_steps": [
                    {"step_id": "locate", "instruction": "Locate the relevant source passage."},
                    {"step_id": "extract", "instruction": "Extract the claim with its supporting evidence."},
                ],
                "input_schema": {"question": "string", "sources": "list[string]"},
                "output_schema": {"claim": "string", "evidence": "list[string]"},
                "failure_guards": ["Do not infer a claim without source evidence."],
            },
        }


class CapturingLLM:
    def __init__(self) -> None:
        self.messages: list[list[dict[str, str]]] = []

    def chat(self, messages: list[dict[str, str]], *, temperature: float = 0.2, max_tokens: int = 1024) -> str:
        self.messages.append(messages)
        return "Reused the selected evidence extraction procedure."


class SkillLifecycleTests(unittest.TestCase):
    def setUp(self) -> None:
        self.agent = Agent("researcher", "Research Agent", "Extract evidence from sources.")
        self.private_bank = PrivateSkillBank()
        self.shared_bank = SharedSkillBank()
        self.failure_bank = FailurePatternBank()
        self.updater = SkillUpdater(
            private_bank=self.private_bank,
            shared_bank=self.shared_bank,
            reviewer=SkillReviewer(),
            validator=ProbeValidator(),
            failure_bank=self.failure_bank,
            self_experience_adapter=SelfExperienceAdapter(CandidateReflectionProvider()),
        )

    def _successful_trajectory(self, task_id: str) -> Trajectory:
        return Trajectory(
            task_id=task_id,
            skill_calls=[
                SkillCall(
                    agent_id=self.agent.id,
                    skill_id=None,
                    subtask_id="extract",
                    input_text="Extract evidence from the supplied sources.",
                    output_text="Claim and cited source passage.",
                )
            ],
        )

    def _successful_evaluation(self, task_id: str) -> Evaluation:
        return Evaluation(
            task_id=task_id,
            task_score=1.0,
            subtask_scores={"extract": 1.0},
            feedback_available=True,
            feedback_source="external_task_evaluator",
        )

    def test_skill_is_created_validated_promoted_persisted_and_reused(self) -> None:
        first = self.updater.update(
            self._successful_trajectory("research_task_1"),
            self._successful_evaluation("research_task_1"),
        )
        self.assertEqual(first.skill_edits[0].action, "create")
        self.assertEqual(first.skill_edits[0].status, "accepted")
        self.assertEqual(len(first.accepted_private_skills), 0)
        candidate = self.private_bank.all_skills()[0]
        self.assertEqual(candidate.status, "pending")
        self.assertEqual(candidate.metadata["evidence_count"], 1)

        second = self.updater.update(
            self._successful_trajectory("research_task_2"),
            self._successful_evaluation("research_task_2"),
        )
        self.assertEqual(len(self.private_bank.all_skills()), 1)
        promoted = self.private_bank.all_skills()[0]
        self.assertEqual(promoted.status, "active")
        self.assertEqual(promoted.metadata["lifecycle_status"], "active")
        self.assertEqual(promoted.metadata["evidence_count"], 2)
        self.assertEqual([skill.id for skill in second.accepted_private_skills], [promoted.id])

        with tempfile.TemporaryDirectory() as directory:
            store = BankStore(Path(directory) / "banks")
            memory = CollaborationUpdater()
            store.save(
                private_bank=self.private_bank,
                shared_bank=self.shared_bank,
                failure_bank=self.failure_bank,
                collaboration_updater=memory,
            )
            loaded_private = PrivateSkillBank()
            loaded_shared = SharedSkillBank()
            loaded_failures = FailurePatternBank()
            loaded_memory = CollaborationUpdater()
            store.load(
                private_bank=loaded_private,
                shared_bank=loaded_shared,
                failure_bank=loaded_failures,
                collaboration_updater=loaded_memory,
            )

        matching_subtask = Subtask(
            "extract",
            "Extract source-backed evidence for a literature question.",
            "Research Agent",
            ["evidence_extraction"],
        )
        retriever = SkillRetriever(loaded_private, loaded_shared)
        selected = retriever.select(self.agent, matching_subtask)
        self.assertIsNotNone(selected)
        self.assertEqual(selected.id, promoted.id)

        task_spec = TaskSpec("research_task_3", "Find evidence in the supplied papers.", [matching_subtask])
        plan = DAGPlanner().build(task_spec, {"extract": self.agent.id}, [self.agent], retriever)
        self.assertEqual(plan.steps[0].skill_id, promoted.id)

        llm = CapturingLLM()
        trajectory = Executor([self.agent], loaded_private.all_skills(), llm_client=llm).run(task_spec, plan)
        self.assertEqual(trajectory.skill_calls[0].skill_id, promoted.id)
        self.assertIn("Skill: Extract source-backed evidence", llm.messages[0][1]["content"])
        self.assertIn("Locate the relevant source passage.", llm.messages[0][1]["content"])

    def test_invalid_candidate_is_rejected_before_entering_private_bank(self) -> None:
        class InvalidReflectionProvider(CandidateReflectionProvider):
            def reflect(self, call: SkillCall, trajectory: Trajectory, skill: object) -> dict[str, object]:
                payload = super().reflect(call, trajectory, skill)
                payload["candidate_skill"] = {"name": "Incomplete skill"}
                return payload

        updater = SkillUpdater(
            private_bank=PrivateSkillBank(),
            shared_bank=SharedSkillBank(),
            reviewer=SkillReviewer(),
            validator=ProbeValidator(),
            self_experience_adapter=SelfExperienceAdapter(InvalidReflectionProvider()),
        )
        record = updater.update(
            self._successful_trajectory("invalid_candidate_task"),
            self._successful_evaluation("invalid_candidate_task"),
        )
        self.assertEqual(len(record.skill_edits), 1)
        self.assertEqual(record.skill_edits[0].status, "rejected")
        self.assertTrue(record.skill_edits[0].rejection_reason)
        self.assertEqual(updater.private_bank.all_skills(), [])

    def test_pending_and_unrelated_private_skills_are_not_reused(self) -> None:
        pending = Skill(
            "pending_extract", "Pending extraction", "private", ["evidence_extraction"],
            "Extract evidence.", owner_agent=self.agent.id, status="pending",
            applicability={"role": "Research Agent"},
        )
        unrelated = Skill(
            "active_translate", "Translate source", "private", ["translation"],
            "Translate the source.", owner_agent=self.agent.id, status="active",
            applicability={"role": "Research Agent"},
        )
        self.private_bank.add(pending)
        self.private_bank.add(unrelated)
        retriever = SkillRetriever(self.private_bank, self.shared_bank)
        subtask = Subtask(
            "extract", "Extract source-backed evidence for a literature question.",
            "Research Agent", ["evidence_extraction"],
        )

        self.assertIsNone(retriever.select(self.agent, subtask))

    def test_failed_refine_updates_content_without_recording_a_success_case(self) -> None:
        skill = Skill(
            "recover_evidence",
            "Recover evidence",
            "private",
            ["evidence_recovery"],
            "Inspect the failed observation.",
            owner_agent=self.agent.id,
            status="active",
            failure_guards=["Do not invent evidence."],
        )
        self.private_bank.add(skill)
        edit = SkillEditProposal(
            action="refine",
            agent_id=self.agent.id,
            evidence_task_id="failed_refine",
            target_skill_id=skill.id,
            proposed_patch={
                "add": {
                    "procedure_steps": [
                        {
                            "step_id": "verify_failure",
                            "instruction": "Verify the failure reason against the environment observation.",
                        }
                    ]
                }
            },
            evidence={"reason": "The prior procedure repeated a failed action."},
            status="accepted",
        )
        trajectory = Trajectory("failed_refine", failures=["environment action failed"])
        evaluation = Evaluation(
            "failed_refine",
            0.0,
            {},
            failure_analysis=["task state was not completed"],
            feedback_available=True,
        )
        record = SkillEvolutionRecord("failed_refine")

        self.updater._mark_refine(edit, trajectory, evaluation, record)

        self.assertIn("Verify the failure reason", skill.procedure)
        self.assertNotIn("failed_refine", skill.success_cases)
        self.assertEqual(skill.metadata["reviewed_failure_task_ids"], ["failed_refine"])
        self.assertEqual(skill.metadata["last_refine_outcome"], "execution_failure")

    def test_infrastructure_failure_is_not_used_for_skill_evolution(self) -> None:
        trajectory = self._successful_trajectory("provider_failure")
        trajectory.failures.append("LLM request failed: timeout contacting provider")
        evaluation = Evaluation(
            "provider_failure",
            0.0,
            {},
            failure_analysis=["provider unavailable"],
            feedback_available=True,
        )

        record = self.updater.update(trajectory, evaluation)

        self.assertEqual(record.metadata["skill_update_skipped"], "infrastructure_failure")
        self.assertEqual(self.private_bank.all_skills(), [])

    def test_pending_skill_is_probed_only_in_training_and_activates_after_successes(self) -> None:
        candidate = Skill(
            "pending_recovery",
            "Recover documented execution contract",
            "private",
            ["evidence_extraction"],
            "Recover and verify one documented execution contract.",
            owner_agent=self.agent.id,
            applicability={"role": "Research Agent"},
            status="pending",
            metadata={
                "lifecycle_status": "candidate",
                "probe_ready": True,
                "evidence_count": 0,
                "source_task_ids": [],
            },
        )
        self.private_bank.add(candidate)
        subtask = Subtask(
            "extract",
            "Extract evidence with a documented recovery procedure.",
            "Research Agent",
            ["evidence_extraction"],
        )
        retriever = SkillRetriever(self.private_bank, self.shared_bank)
        planner = DAGPlanner()
        planner.SKILL_CANDIDATE_PROBE_RATE = 1.0

        frozen_spec = TaskSpec("frozen", "Extract evidence.", [subtask])
        frozen_spec.metadata["allow_skill_candidates"] = False
        frozen = planner.build(frozen_spec, {"extract": self.agent.id}, [self.agent], retriever)
        self.assertIsNone(frozen.steps[0].skill_id)

        training_spec = TaskSpec("training", "Extract evidence.", [subtask])
        training_spec.metadata["allow_skill_candidates"] = True
        training = planner.build(training_spec, {"extract": self.agent.id}, [self.agent], retriever)
        self.assertEqual(training.steps[0].skill_id, candidate.id)
        self.assertEqual(training.steps[0].metadata["skill_selection_mode"], "candidate_probe")

        for task_id in ["probe_success_1", "probe_success_2"]:
            self.updater.update(
                Trajectory(
                    task_id,
                    skill_calls=[
                        SkillCall(self.agent.id, candidate.id, "extract", "input", "output")
                    ],
                ),
                self._successful_evaluation(task_id),
            )

        self.assertEqual(candidate.status, "active")
        self.assertEqual(candidate.success_cases, ["probe_success_1", "probe_success_2"])
        self.assertEqual(candidate.metadata["evidence_count"], 2)

    def test_runtime_agent_role_overrides_builder_supplied_agent_id(self) -> None:
        class WrongRoleProvider(CandidateReflectionProvider):
            def reflect(self, call: SkillCall, trajectory: Trajectory, skill: object) -> dict[str, object]:
                payload = super().reflect(call, trajectory, skill)
                payload["applicability"] = {"role": call.agent_id, "environment": "test"}
                candidate = dict(payload["candidate_skill"])
                candidate["applicability"] = {"role": call.agent_id, "environment": "test"}
                payload["candidate_skill"] = candidate
                return payload

        updater = SkillUpdater(
            private_bank=PrivateSkillBank(),
            shared_bank=SharedSkillBank(),
            reviewer=SkillReviewer(),
            validator=ProbeValidator(),
            self_experience_adapter=SelfExperienceAdapter(WrongRoleProvider()),
            agent_roles={self.agent.id: self.agent.role},
        )

        updater.update(
            self._successful_trajectory("canonical_role"),
            self._successful_evaluation("canonical_role"),
        )

        self.assertEqual(updater.private_bank.all_skills()[0].applicability["role"], "Research Agent")

    def test_shared_promotion_rebuilds_cross_agent_evidence_after_reload(self) -> None:
        agent_a = Agent("researcher_a", "Research Agent", "Extract evidence.")
        agent_b = Agent("researcher_b", "Research Agent", "Extract evidence independently.")
        common = {
            "name": "Recover missing evidence",
            "scope": "private",
            "trigger": ["evidence_recovery"],
            "procedure": "Identify missing evidence, recover it, and verify completion.",
            "input_schema": {"observation": "string"},
            "output_schema": {"evidence": "object", "completion_ready": "boolean"},
            "applicability": {"role": "Research Agent", "environment": "test"},
            "failure_guards": ["Do not finalize without evidence."],
        }
        skill_a = Skill(
            id="private_a",
            owner_agent=agent_a.id,
            success_cases=["task_a"],
            status="active",
            **common,
        )
        skill_b = Skill(
            id="private_b",
            owner_agent=agent_b.id,
            success_cases=[],
            status="pending",
            **common,
        )
        private = PrivateSkillBank()
        private.add(skill_a)
        private.add(skill_b)
        shared = SharedSkillBank()
        updater = SkillUpdater(
            private_bank=private,
            shared_bank=shared,
            reviewer=SkillReviewer(),
            validator=ProbeValidator(),
        )

        self.assertIsNone(updater._maybe_promote_shared(skill_a, "task_a"))
        self.assertEqual(shared.list_all(), [])

        subtask = Subtask(
            "recover", "Recover missing evidence.", "Research Agent", ["evidence_recovery"]
        )
        with tempfile.TemporaryDirectory() as directory:
            store = BankStore(Path(directory) / "banks")
            store.save(
                private_bank=private,
                shared_bank=shared,
                failure_bank=FailurePatternBank(),
                collaboration_updater=CollaborationUpdater(),
            )
            loaded_private = PrivateSkillBank()
            loaded_shared = SharedSkillBank()
            store.load(
                private_bank=loaded_private,
                shared_bank=loaded_shared,
                failure_bank=FailurePatternBank(),
                collaboration_updater=CollaborationUpdater(),
                keep_seed_shared=False,
            )

        reloaded_updater = SkillUpdater(
            private_bank=loaded_private,
            shared_bank=loaded_shared,
            reviewer=SkillReviewer(),
            validator=ProbeValidator(),
        )
        loaded_b = loaded_private.find("private_b")
        self.assertIsNotNone(loaded_b)
        loaded_b.status = "active"
        loaded_b.success_cases.append("task_b")
        promoted = reloaded_updater._maybe_promote_shared(loaded_b, "task_b")

        self.assertIsNotNone(promoted)
        self.assertEqual(promoted.status, "active")
        self.assertEqual(
            set(promoted.metadata["source_agents"]), {agent_a.id, agent_b.id}
        )
        self.assertEqual(set(promoted.success_cases), {"task_a", "task_b"})
        self.assertEqual(promoted.input_schema, common["input_schema"])
        self.assertEqual(promoted.failure_guards, common["failure_guards"])
        self.assertEqual(
            SkillRetriever(PrivateSkillBank(), loaded_shared).select(agent_b, subtask).id,
            promoted.id,
        )
        outsider = Agent("researcher_c", "Research Agent", "Another researcher.")
        self.assertIsNone(
            SkillRetriever(PrivateSkillBank(), loaded_shared).select(outsider, subtask)
        )


if __name__ == "__main__":
    unittest.main()
