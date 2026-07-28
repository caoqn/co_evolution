from __future__ import annotations

import unittest

from co_evolution.evolution.collaboration_reflection import CollaborationReflection, TeamTemplateReflection
from co_evolution.evolution.collaboration_updater import CollaborationUpdater
from co_evolution.planning.planner import DAGPlanner
from co_evolution.planning.role_assigner import RoleAssigner
from co_evolution.schemas import Agent, CollaborationMemory, Evaluation, Plan, Subtask, TaskSpec, Trajectory
from co_evolution.skills.private_bank import PrivateSkillBank
from co_evolution.skills.retriever import SkillRetriever
from co_evolution.skills.shared_bank import SharedSkillBank


class TeamTemplateTests(unittest.TestCase):
    def setUp(self) -> None:
        self.agents = [
            Agent("reader_a", "Reading Agent", "Read evidence."),
            Agent("reader_b", "Reading Agent", "Read evidence carefully."),
            Agent("verifier", "Verification Agent", "Verify evidence."),
        ]
        self.task_spec = TaskSpec(
            "task",
            "Read a paper and verify its evidence.",
            [
                Subtask("read", "Extract paper evidence.", "Reading Agent", ["evidence_extraction"]),
                Subtask("verify", "Verify extracted evidence.", "Verification Agent", ["verification"]),
            ],
        )

    def test_matching_template_selects_preferred_agents_without_changing_dag(self) -> None:
        memory = CollaborationMemory(
            "paper_reading",
            {
                "team_templates": [
                    {
                        "template_id": "paper_reading_team",
                        "task_cluster": "paper_reading",
                        "applicability": {
                            "task_types": ["paper_reading"],
                            "required_functions_all": ["evidence_extraction", "verification"],
                            "keywords_any": ["paper"],
                            "role_match": "exact",
                        },
                        "role_slots": [
                            {"role": "Reading Agent", "count": 1},
                            {"role": "Verification Agent", "count": 1},
                        ],
                        "preferred_agents_by_role": {
                            "Reading Agent": ["reader_b"],
                            "Verification Agent": ["verifier"],
                        },
                        "status": "active",
                        "successful_task_ids": ["old_1", "old_2"],
                    }
                ]
            },
        )
        assigner = RoleAssigner()
        assignments = assigner.assign(self.task_spec, self.agents, memory)
        plan = DAGPlanner().build(
            self.task_spec,
            assignments,
            self.agents,
            SkillRetriever(PrivateSkillBank(), SharedSkillBank()),
            memory,
        )

        self.assertEqual(assignments, {"read": "reader_b", "verify": "verifier"})
        self.assertEqual(assigner.last_metadata["selected_template_id"], "paper_reading_team")
        self.assertEqual(plan.metadata["execution_layers"], [["read", "verify"]])
        self.assertEqual([step.dependency for step in plan.steps], [[], []])

    def test_updater_persists_task_conditions_and_rejects_unknown_preference(self) -> None:
        updater = CollaborationUpdater()
        valid = CollaborationReflection(
            team_template_update=TeamTemplateReflection(
                action="create",
                reason="reader_b and verifier performed well on paper tasks",
                applicability={"keywords_any": ["paper"], "role_match": "exact"},
                role_slots=[
                    {"role": "Reading Agent", "count": 1},
                    {"role": "Verification Agent", "count": 1},
                ],
                preferred_agents_by_role={
                    "Reading Agent": ["reader_b"],
                    "Verification Agent": ["verifier"],
                },
            )
        )
        memory = updater.update(
            "paper_reading",
            Plan("task", []),
            Trajectory("task"),
            Evaluation("task", 1.0, {}, feedback_available=True),
            self.agents,
            valid,
        )
        template = memory.metadata["team_templates"][0]
        self.assertEqual(template["applicability"]["task_types"], ["paper_reading"])
        self.assertEqual(template["preferred_agents_by_role"]["Reading Agent"], ["reader_b"])

        invalid = CollaborationReflection(
            team_template_update=TeamTemplateReflection(
                action="create",
                reason="invalid agent",
                role_slots=[{"role": "Reading Agent", "count": 1}],
                preferred_agents_by_role={"Reading Agent": ["missing"]},
            )
        )
        updated = updater.update(
            "paper_reading",
            Plan("task_2", []),
            Trajectory("task_2"),
            Evaluation("task_2", 1.0, {}, feedback_available=True),
            self.agents,
            invalid,
        )
        self.assertEqual(len(updated.metadata["team_templates"]), 1)

    def test_disabled_templates_force_role_matching_fallback(self) -> None:
        memory = CollaborationMemory(
            "paper_reading",
            {
                "team_templates": [
                    {
                        "template_id": "paper_reading_team",
                        "applicability": {"task_types": ["paper_reading"], "role_match": "exact"},
                        "role_slots": [
                            {"role": "Reading Agent", "count": 1},
                            {"role": "Verification Agent", "count": 1},
                        ],
                        "preferred_agents_by_role": {
                            "Reading Agent": ["reader_b"],
                            "Verification Agent": ["verifier"],
                        },
                        "status": "active",
                    }
                ]
            },
        )
        assigner = RoleAssigner()
        assignments = assigner.assign(self.task_spec, self.agents, memory, use_team_templates=False)

        self.assertEqual(assignments, {"read": "reader_a", "verify": "verifier"})
        self.assertFalse(assigner.last_metadata["team_templates_enabled"])
        self.assertIsNone(assigner.last_metadata["selected_template_id"])

    def test_frozen_task_excludes_candidate_template(self) -> None:
        self.task_spec.metadata["allow_template_candidates"] = False
        memory = CollaborationMemory(
            "paper_reading",
            {
                "team_templates": [
                    {
                        "template_id": "candidate_team",
                        "applicability": {"task_types": ["paper_reading"], "role_match": "exact"},
                        "role_slots": [
                            {"role": "Reading Agent", "count": 1},
                            {"role": "Verification Agent", "count": 1},
                        ],
                        "preferred_agents_by_role": {
                            "Reading Agent": ["reader_b"],
                            "Verification Agent": ["verifier"],
                        },
                        "status": "candidate",
                        "probe_ready": True,
                    }
                ]
            },
        )

        assigner = RoleAssigner()
        assignments = assigner.assign(self.task_spec, self.agents, memory)

        self.assertEqual(assignments["read"], "reader_a")
        self.assertIsNone(assigner.last_metadata["selected_template_id"])

    def test_history_and_training_exploration_jointly_select_active_templates(self) -> None:
        role_slots = [
            {"role": "Reading Agent", "count": 1},
            {"role": "Verification Agent", "count": 1},
        ]
        common = {
            "status": "active",
            "applicability": {"task_types": ["paper_reading"], "role_match": "exact"},
            "role_slots": role_slots,
        }
        proven = {
            **common,
            "template_id": "proven",
            "preferred_agents_by_role": {
                "Reading Agent": ["reader_a"], "Verification Agent": ["verifier"]
            },
            "successful_task_ids": [f"success_{index}" for index in range(20)],
            "failed_task_ids": [],
        }
        unexplored = {
            **common,
            "template_id": "unexplored",
            "preferred_agents_by_role": {
                "Reading Agent": ["reader_b"], "Verification Agent": ["verifier"]
            },
            "successful_task_ids": [],
            "failed_task_ids": [],
        }
        memory = CollaborationMemory(
            "paper_reading", {"team_templates": [proven, unexplored]}
        )

        training_assigner = RoleAssigner()
        training = training_assigner.assign(self.task_spec, self.agents, memory)
        self.assertEqual(training["read"], "reader_b")
        self.assertEqual(training_assigner.last_metadata["selected_template_id"], "unexplored")
        features = training_assigner.last_metadata["candidate_templates"][2]["selection_features"]
        self.assertTrue(features["exploration_enabled"])

        self.task_spec.metadata["allow_template_candidates"] = False
        frozen_assigner = RoleAssigner()
        frozen = frozen_assigner.assign(self.task_spec, self.agents, memory)
        self.assertEqual(frozen["read"], "reader_a")
        self.assertEqual(frozen_assigner.last_metadata["selected_template_id"], "proven")

    def test_fallback_and_template_compete_on_the_same_historical_utility_scale(self) -> None:
        self.task_spec.metadata["allow_template_candidates"] = False
        memory = CollaborationMemory(
            "paper_reading",
            {
                "fallback_outcomes": {"f1": 1.0, "f2": 1.0, "f3": 1.0},
                "team_templates": [
                    {
                        "template_id": "poor_template",
                        "status": "active",
                        "applicability": {
                            "task_types": ["paper_reading"],
                            "keywords_any": ["paper"],
                            "role_match": "exact",
                        },
                        "role_slots": [
                            {"role": "Reading Agent", "count": 1},
                            {"role": "Verification Agent", "count": 1},
                        ],
                        "preferred_agents_by_role": {
                            "Reading Agent": ["reader_b"],
                            "Verification Agent": ["verifier"],
                        },
                        "outcome_scores": {"t1": 0.0, "t2": 0.0, "t3": 0.0},
                    }
                ],
            },
        )

        assigner = RoleAssigner()
        assignments = assigner.assign(self.task_spec, self.agents, memory)

        self.assertEqual(assignments["read"], "reader_a")
        self.assertIsNone(assigner.last_metadata["selected_template_id"])
        candidates = assigner.last_metadata["candidate_templates"]
        self.assertGreater(candidates[0]["score"], candidates[1]["score"])

    def test_template_outcome_requires_valid_rollout_and_real_assignment_exposure(self) -> None:
        updater = CollaborationUpdater()
        updater.memories["paper_reading"] = CollaborationMemory(
            "paper_reading",
            {
                "team_templates": [
                    {
                        "template_id": "paper_team",
                        "status": "active",
                        "outcome_scores": {},
                    }
                ]
            },
        )
        assignment = {
            "selected_template_id": "paper_team",
            "assignments": {"read": "reader_b", "verify": "verifier"},
            "fallback_assignments": {"read": "reader_a", "verify": "verifier"},
        }
        valid_plan = Plan("valid", [], metadata={"assignment_metadata": assignment})
        memory = updater.update(
            "paper_reading",
            valid_plan,
            Trajectory("valid"),
            Evaluation("valid", 1.0, {}, feedback_available=True),
        )
        template = memory.metadata["team_templates"][0]
        self.assertEqual(template["outcome_scores"], {"valid": 1.0})
        self.assertEqual(template["last_attribution"]["exposure_count"], 1)

        no_exposure_assignment = {
            **assignment,
            "assignments": dict(assignment["fallback_assignments"]),
        }
        memory = updater.update(
            "paper_reading",
            Plan("no_exposure", [], metadata={"assignment_metadata": no_exposure_assignment}),
            Trajectory("no_exposure"),
            Evaluation("no_exposure", 1.0, {}, feedback_available=True),
        )
        template = memory.metadata["team_templates"][0]
        self.assertNotIn("no_exposure", template["outcome_scores"])
        self.assertIn("no_exposure", template["inconclusive_task_ids"])

        invalid_plan = Plan("invalid", [], metadata={"assignment_metadata": assignment})
        memory = updater.update(
            "paper_reading",
            invalid_plan,
            Trajectory("invalid", failures=["LLM request failed: timeout contacting provider"]),
            Evaluation("invalid", 0.0, {}, feedback_available=True),
        )
        template = memory.metadata["team_templates"][0]
        self.assertNotIn("invalid", template["outcome_scores"])
        self.assertEqual(memory.metadata["last_outcome_attribution"]["category"], "infrastructure_failure")


if __name__ == "__main__":
    unittest.main()
