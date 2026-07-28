from __future__ import annotations

import json
import unittest

from co_evolution.evolution.probe_validator import ProbeValidator
from co_evolution.evolution.probe_runner import CheapProxyProbeRunner
from co_evolution.evolution.self_experience_adapter import SelfExperienceAdapter
from co_evolution.evolution.skill_updater import SkillUpdater
from co_evolution.schemas import Evaluation, Skill, SkillCall, SkillEditProposal, Trajectory
from co_evolution.skills.private_bank import PrivateSkillBank
from co_evolution.skills.reviewer import SkillReviewer
from co_evolution.skills.shared_bank import SharedSkillBank


class StagedSkillLLM:
    def __init__(self) -> None:
        self.system_prompts: list[str] = []

    def chat_structured(self, messages, *, temperature=0.2, max_tokens=1024):
        system = str(messages[0]["content"])
        self.system_prompts.append(system)
        if "reflecting on your completed work" in system:
            return json.dumps(
                {
                    "analysis": {
                        "task_goal": "Create a calendar event with the requested attendees.",
                        "approach_taken": ["Called create_event before resolving attendee identifiers."],
                        "effective_actions": [],
                        "ineffective_actions": [
                            {
                                "action": "create_event",
                                "evidence": "API returned attendee_not_found",
                                "root_cause": "The attendee email had not been resolved.",
                                "better_action": "Resolve the contact email first.",
                            }
                        ],
                        "decision_points": [],
                        "root_cause": "A human name was passed where the API required an email address.",
                        "better_strategy": ["Resolve each attendee name to an email before event creation."],
                    },
                    "evidence": {
                        "trajectory_facts": [
                            {"source": "environment", "fact": "attendee_not_found for Alice"}
                        ]
                    },
                    "applicability": {
                        "environment": "appworld",
                        "role": "app_transaction_executor",
                        "preconditions": ["event request contains attendee names"],
                    },
                    "skill_signal": "new_reusable_pattern",
                    "reusable_pattern": "Resolve attendee names to API-ready email identifiers before creating an event.",
                    "suggested_change": {
                        "procedure_steps": ["Resolve attendee identity", "Create event with resolved email"]
                    },
                }
            )
        if "post-task Skill Builder" in system:
            return json.dumps(
                {
                    "decision": "propose",
                    "issue_type": "unresolved_attendee_identifier",
                    "reason": "The trajectory exposes a reusable identifier-resolution prerequisite.",
                    "evidence": {
                        "trajectory_facts": [
                            {"source": "environment", "fact": "attendee_not_found for Alice"}
                        ],
                        "skill_assessment": "No selected skill covers attendee name-to-email resolution.",
                    },
                    "applicability": {
                        "environment": "appworld",
                        "role": "app_transaction_executor",
                        "preconditions": ["event request contains attendee names"],
                    },
                    "patch": {"add": {}},
                    "candidate_skill": {
                        "name": "Resolve calendar attendee identifiers",
                        "applicability": {
                            "environment": "appworld",
                            "role": "app_transaction_executor",
                            "preconditions": ["event request contains attendee names"],
                        },
                        "trigger": ["calendar_attendee_name_requires_email_resolution"],
                        "procedure_steps": [
                            {"step_id": "resolve", "instruction": "Query contacts to map every requested attendee name to an email address."},
                            {"step_id": "create", "instruction": "Call the calendar creation API only with the resolved email list."},
                        ],
                        "input_schema": {"attendee_names": "list[string]"},
                        "output_schema": {"attendee_emails": "list[string]"},
                        "failure_guards": ["Do not pass unresolved human names as attendee identifiers."],
                    },
                }
            )
        raise AssertionError(f"unexpected system prompt: {system}")


class SkillBuilderPipelineTests(unittest.TestCase):
    def _trajectory(self) -> Trajectory:
        return Trajectory(
            task_id="calendar_failure",
            skill_calls=[
                SkillCall(
                    agent_id="app_transaction_executor",
                    skill_id=None,
                    subtask_id="execute",
                    input_text="Create a calendar event and invite Alice.",
                    output_text="Called create_event with attendee Alice.",
                )
            ],
            failures=["Calendar API rejected the unresolved attendee identifier."],
            environment_events=[{"output": "attendee_not_found for Alice"}],
        )

    def _evaluation(self) -> Evaluation:
        return Evaluation(
            task_id="calendar_failure",
            task_score=0.0,
            subtask_scores={"execute": 0.0},
            failure_analysis=["Calendar API rejected the unresolved attendee identifier."],
            feedback_available=True,
            feedback_source="appworld",
        )

    def test_detailed_reflection_and_builder_are_separate_calls(self) -> None:
        llm = StagedSkillLLM()
        private = PrivateSkillBank()
        updater = SkillUpdater(
            private_bank=private,
            shared_bank=SharedSkillBank(),
            reviewer=SkillReviewer(),
            validator=ProbeValidator(),
            llm_client=llm,
        )

        record = updater.update(self._trajectory(), self._evaluation())

        self.assertEqual(len(llm.system_prompts), 2)
        self.assertIn("reflecting on your completed work", llm.system_prompts[0])
        self.assertIn("post-task Skill Builder", llm.system_prompts[1])
        self.assertEqual(record.skill_edits[0].status, "accepted")
        self.assertEqual(private.all_skills()[0].name, "Resolve calendar attendee identifiers")
        self.assertNotIn("failure recovery", private.all_skills()[0].name.lower())
        self.assertEqual(record.metadata["agent_experience_count"], 1)

    def test_no_llm_records_failure_without_creating_generic_skill(self) -> None:
        private = PrivateSkillBank()
        updater = SkillUpdater(
            private_bank=private,
            shared_bank=SharedSkillBank(),
            reviewer=SkillReviewer(),
            validator=ProbeValidator(),
        )

        trajectory = self._trajectory()
        record = updater.update(trajectory, self._evaluation())

        self.assertEqual(private.all_skills(), [])
        self.assertEqual(record.skill_edits, [])
        self.assertEqual(record.metadata["agent_experience_count"], 1)
        self.assertTrue(trajectory.metadata["failure_experience_fallback"])

    def test_fallback_experience_uses_canonical_role_and_local_runtime_root_cause(self) -> None:
        updater = SkillUpdater(
            private_bank=PrivateSkillBank(),
            shared_bank=SharedSkillBank(),
            reviewer=SkillReviewer(),
            validator=ProbeValidator(),
            agent_roles={"app_transaction_executor": "App Executor"},
        )
        trajectory = self._trajectory()
        trajectory.skill_calls[0].input_text += " selected_api must be non-empty"
        trajectory.skill_calls[0].output_text = "Executor blocked: no valid ActionContract."

        record = updater.update(trajectory, self._evaluation())

        experience = record.metadata["agent_experiences"][0]
        self.assertEqual(experience["applicability"]["role"], "App Executor")
        self.assertIn("selected_api must be non-empty", experience["analysis"]["root_cause"])
        self.assertTrue(experience["analysis"]["better_strategy"])

    def test_structured_failure_guard_is_normalized_and_validated(self) -> None:
        adapter = SelfExperienceAdapter()
        patch = adapter._normalize_patch(
            {
                "add": {
                    "failure_guards": [
                        {
                            "condition": "the navigator omitted the business API contract",
                            "action": "request a documented contract before execution",
                        }
                    ]
                }
            }
        )
        self.assertEqual(
            patch["add"]["failure_guards"],
            [
                "When the navigator omitted the business API contract, request a documented contract before execution"
            ],
        )
        old = Skill("execution", "Execution", "shared", ["api_execution"], "Execute one documented action.")
        new = Skill(
            "execution", "Execution", "shared", ["api_execution"], "Execute one documented action.",
            failure_guards=patch["add"]["failure_guards"],
        )
        edit = SkillEditProposal(
            action="refine",
            agent_id="executor",
            evidence_task_id="task",
            target_skill_id="execution",
            proposed_patch=patch,
            evidence={"reason": "The executor was blocked because no documented API contract was supplied."},
        )
        result = CheapProxyProbeRunner().compare_refine(old, new, edit)
        self.assertTrue(result.accepted)

    def test_reflection_normalizer_supplies_known_agent_role(self) -> None:
        adapter = SelfExperienceAdapter()
        trajectory = self._trajectory()
        call = trajectory.skill_calls[0]
        payload = {
            "analysis": {"root_cause": "The attendee identifier was unresolved."},
            "evidence": {
                "trajectory_facts": [
                    {"source": "environment", "fact": "attendee_not_found for Alice"}
                ]
            },
            "skill_signal": "new_reusable_pattern",
            "reusable_pattern": "Resolve attendee names to email identifiers before event creation.",
            "suggested_change": {},
        }
        experience = adapter._normalise_experience(payload, call, trajectory)
        self.assertIsNotNone(experience)
        self.assertEqual(experience.applicability["role"], "app_transaction_executor")


if __name__ == "__main__":
    unittest.main()
