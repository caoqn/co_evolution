from __future__ import annotations

import json
import unittest

from co_evolution.evolution.collaboration_reflection import (
    CollaborationReflectionAdapter,
    LLMCollaborationReflectionProvider,
)
from co_evolution.evolution.collaboration_updater import CollaborationUpdater
from co_evolution.execution.appworld_executor import AppWorldRolloutExecutor
from co_evolution.planning.planner import DAGPlanner
from co_evolution.schemas import Agent, CollaborationMemory, Evaluation, Plan, PlanStep, Subtask, TaskSpec, Trajectory


class ScriptedLLM:
    def __init__(self, responses: list[str]) -> None:
        self.responses = iter(responses)
        self.messages: list[list[dict[str, str]]] = []

    def chat(self, messages: list[dict[str, str]], *, temperature: float = 0.2, max_tokens: int = 1024) -> str:
        self.messages.append(messages)
        return next(self.responses)


class FailingThenScriptedLLM(ScriptedLLM):
    def __init__(self, response: str) -> None:
        super().__init__([response])
        self.calls = 0

    def chat(self, messages: list[dict[str, str]], *, temperature: float = 0.2, max_tokens: int = 1024) -> str:
        self.calls += 1
        if self.calls == 1:
            raise RuntimeError("temporary provider failure")
        return super().chat(messages, temperature=temperature, max_tokens=max_tokens)


class ProtocolTask:
    instruction = "Prepare and verify a concise handoff."
    allowed_apps: list[str] = []


class ActionProtocolTask:
    instruction = "Complete the stateful task and verify it."
    allowed_apps = ["supervisor"]


class ProtocolWorld:
    task = ProtocolTask()

    def task_completed(self) -> bool:
        return True


class ActionProtocolWorld:
    task = ActionProtocolTask()

    def __init__(self) -> None:
        self.completed = False

    def execute(self, code: str) -> str:
        if "apis.supervisor.complete_task()" in code:
            self.completed = True
            return "Task marked complete."
        return "ok"

    def task_completed(self) -> bool:
        return self.completed


class ProtocolExecutionTests(unittest.TestCase):
    def test_role_seed_is_fallback_and_agent_rule_inherits_its_guidance(self) -> None:
        memory = CollaborationMemory(
            "appworld",
            {
                "protocol_graph": {
                    "seed": {
                        "protocol_id": "seed",
                        "from_role": "Task Planner",
                        "to_role": "State Verifier",
                        "instruction": "Always include the goal and constraints.",
                        "payload_schema": {"required_fields": ["goal", "constraints"]},
                        "status": "active_seed",
                        "enforcement": "soft",
                    },
                    "learned": {
                        "protocol_id": "learned",
                        "from_agent": "planner",
                        "to_agent": "verifier",
                        "instruction": "Also include unresolved evidence gaps.",
                        "payload_schema": {"required_fields": ["evidence_gaps"]},
                        "status": "active",
                    },
                }
            },
        )
        task = TaskSpec("seed_task", "Plan and verify.", [], metadata={"task_type": "appworld"})
        planner = DAGPlanner()

        merged = planner._protocol_for_transition(
            "planner", "verifier", memory, task, False, "Task Planner", "State Verifier"
        )
        fallback = planner._protocol_for_transition(
            "other_planner", "other_verifier", memory, task, False, "Task Planner", "State Verifier"
        )

        self.assertEqual(merged["protocol_id"], "learned")
        self.assertEqual(merged["inherited_seed_protocol_id"], "seed")
        self.assertIn("Always include", merged["instruction"])
        self.assertEqual(merged["payload_schema"]["required_fields"], ["evidence_gaps"])
        self.assertEqual(fallback["protocol_id"], "seed")
        self.assertEqual(fallback["selection_mode"], "role_seed_fallback")
        self.assertEqual(fallback["enforcement"], "soft")

    def test_unconfigured_dependency_is_observed_without_becoming_protocol_event(self) -> None:
        task_spec = TaskSpec(
            "observed_handoff",
            "Prepare and verify evidence.",
            [
                Subtask("plan", "Prepare evidence.", "Task Planner"),
                Subtask("verify", "Verify evidence.", "State Verifier", dependencies=["plan"]),
            ],
        )
        plan = Plan(
            "observed_handoff",
            [
                PlanStep(1, "plan", "planner", None, None, "artifact_plan"),
                PlanStep(
                    2,
                    "verify",
                    "verifier",
                    None,
                    "artifact_plan",
                    "artifact_verify",
                    dependency=["artifact_plan"],
                ),
            ],
        )
        executor = AppWorldRolloutExecutor(
            [
                Agent("planner", "Task Planner", "Plan."),
                Agent("verifier", "State Verifier", "Verify."),
            ],
            [],
            ScriptedLLM(["Evidence A.", "Evidence A is usable."]),
        )

        trajectory = executor.run(ProtocolWorld(), task_spec, plan)

        self.assertEqual(trajectory.protocol_events, [])
        self.assertEqual(len(trajectory.handoff_observations), 1)
        observation = trajectory.handoff_observations[0]
        self.assertEqual(observation["edge_id"], "planner->verifier")
        self.assertTrue(observation["received"])
        self.assertTrue(observation["receiver_output_present"])
        self.assertIsNone(observation["protocol_id"])
        self.assertEqual(observation["receiver_status"], "produced_output")
        self.assertFalse(observation["rework_required"])
        self.assertEqual(observation["attribution_status"], "no_direct_failure_observed")

    def test_blocked_receiver_is_routed_to_reflection_without_preassigned_blame(self) -> None:
        executor = AppWorldRolloutExecutor([], [], ScriptedLLM([]))
        trajectory = Trajectory("blocked_handoff")
        observation = {
            "used_by": "artifact_execute",
            "receiver_output_present": False,
            "missing_information": [],
        }
        trajectory.handoff_observations.append(observation)

        executor._finalize_incoming_handoff_evidence(
            trajectory,
            "artifact_execute",
            "Executor blocked: Navigator did not provide documented business APIs.",
            [observation],
        )

        self.assertEqual(observation["receiver_status"], "blocked")
        self.assertTrue(observation["rework_required"])
        self.assertEqual(observation["attribution_status"], "needs_reflection")
        self.assertEqual(observation["missing_information"], [])

    def test_receiver_output_with_environment_error_requires_reflection(self) -> None:
        executor = AppWorldRolloutExecutor([], [], ScriptedLLM([]))
        trajectory = Trajectory("error_handoff")
        observation = {"used_by": "artifact_execute", "missing_information": []}

        executor._finalize_incoming_handoff_evidence(
            trajectory,
            "artifact_execute",
            'Action output\nException: Response status code is 409: {"message":"already exists"}',
            [observation],
        )

        self.assertEqual(observation["receiver_status"], "produced_with_errors")
        self.assertTrue(observation["rework_required"])
        self.assertEqual(observation["attribution_status"], "needs_reflection")

    def test_reflector_can_create_candidate_from_unconfigured_handoff_observation(self) -> None:
        response = json.dumps(
            {
                "protocol_updates": [
                    {
                        "action": "create",
                        "from_agent": "planner",
                        "to_agent": "verifier",
                        "reason": "The verifier needed an explicit evidence summary.",
                        "evidence": {"from_artifact": "artifact_plan"},
                        "proposed_patch": {
                            "instruction": "Provide evidence and unresolved questions.",
                            "payload_schema": {"required_fields": ["evidence", "open_questions"]},
                        },
                    }
                ]
            }
        )
        llm = ScriptedLLM([response])
        agents = [
            Agent("planner", "Task Planner", "Plan."),
            Agent("verifier", "State Verifier", "Verify."),
        ]
        task_spec = TaskSpec(
            "candidate_task",
            "Plan and verify.",
            [
                Subtask("plan", "Plan.", "Task Planner"),
                Subtask("verify", "Verify.", "State Verifier", dependencies=["plan"]),
            ],
        )
        plan = Plan(
            "candidate_task",
            [
                PlanStep(1, "plan", "planner", None, None, "artifact_plan"),
                PlanStep(2, "verify", "verifier", None, "artifact_plan", "artifact_verify", dependency=["artifact_plan"]),
            ],
        )
        trajectory = Trajectory(
            "candidate_task",
            handoff_observations=[
                {
                    "edge_id": "planner->verifier",
                    "from_agent": "planner",
                    "to_agent": "verifier",
                    "from_artifact": "artifact_plan",
                    "used_by": "artifact_verify",
                    "received": True,
                    "context_injected": True,
                    "receiver_output_present": True,
                    "protocol_id": None,
                    "evolvable": True,
                }
            ],
        )
        reflection = CollaborationReflectionAdapter(
            LLMCollaborationReflectionProvider(llm)
        ).reflect(
            "appworld",
            task_spec,
            plan,
            trajectory,
            Evaluation("candidate_task", 0.5, {}, feedback_available=True),
            agents,
        )
        memory = CollaborationUpdater().update(
            "appworld",
            plan,
            trajectory,
            Evaluation("candidate_task", 0.5, {}, feedback_available=True),
            agents,
            reflection,
        )

        graph = memory.metadata["protocol_graph"]
        self.assertEqual(len(graph), 1)
        candidate = next(iter(graph.values()))
        self.assertEqual(candidate["status"], "candidate")
        self.assertEqual(candidate["from_agent"], "planner")
        prompt_payload = json.loads(llm.messages[0][1]["content"])
        self.assertEqual(prompt_payload["handoff_observations"][0]["protocol_id"], None)

    def test_collaboration_reflection_repairs_malformed_json_without_losing_proposal(self) -> None:
        malformed = "{'protocol_updates': [{'action': 'create'}]}"
        repaired = json.dumps(
            {
                "protocol_updates": [
                    {
                        "action": "create",
                        "from_agent": "planner",
                        "to_agent": "verifier",
                        "reason": "The evidence summary was missing.",
                        "evidence": {"task_id": "repair_task"},
                        "proposed_patch": {
                            "instruction": "Provide a concise evidence summary.",
                            "payload_schema": {"required_fields": ["summary"]},
                        },
                    }
                ],
                "team_template_update": None,
            }
        )
        llm = ScriptedLLM([malformed, repaired])
        agents = [
            Agent("planner", "Task Planner", "Plan."),
            Agent("verifier", "State Verifier", "Verify."),
        ]
        task_spec = TaskSpec(
            "repair_task",
            "Plan and verify.",
            [Subtask("plan", "Plan.", "Task Planner")],
        )
        adapter = CollaborationReflectionAdapter(
            LLMCollaborationReflectionProvider(llm)
        )

        reflection = adapter.reflect(
            "appworld",
            task_spec,
            Plan("repair_task", []),
            Trajectory("repair_task"),
            Evaluation("repair_task", 0.0, {}, feedback_available=True),
            agents,
        )

        self.assertEqual(len(reflection.protocol_updates), 1)
        self.assertEqual(adapter.last_diagnostics["status"], "parsed_after_repair")
        self.assertEqual(
            adapter.last_diagnostics["attempts"],
            [
                {"status": "invalid_json", "response_chars": len(malformed)},
                {"status": "parsed", "response_chars": len(repaired)},
            ],
        )
        self.assertIn("do not add a new proposal", llm.messages[1][0]["content"])

    def test_collaboration_reflection_retries_one_transient_provider_error(self) -> None:
        llm = FailingThenScriptedLLM('{"protocol_updates": []}')
        adapter = CollaborationReflectionAdapter(
            LLMCollaborationReflectionProvider(llm)
        )

        reflection = adapter.reflect(
            "appworld",
            TaskSpec("retry_task", "Retry reflection.", []),
            Plan("retry_task", []),
            Trajectory("retry_task"),
            Evaluation("retry_task", 0.0, {}, feedback_available=True),
            [],
        )

        self.assertEqual(reflection.protocol_updates, [])
        self.assertEqual(adapter.last_diagnostics["status"], "parsed")
        self.assertEqual(adapter.last_diagnostics["request_retry_count"], 1)

    def test_unique_observed_role_edge_is_normalized_to_agent_ids(self) -> None:
        response = json.dumps(
            {
                "protocol_updates": [
                    {
                        "action": "create",
                        "from_agent": "Task Planner",
                        "to_agent": "State Verifier",
                        "reason": "The verifier lacked a concise summary.",
                        "evidence": {"task_id": "role_edge_task"},
                        "proposed_patch": {"instruction": "Provide a concise summary."},
                    }
                ]
            }
        )
        adapter = CollaborationReflectionAdapter(
            LLMCollaborationReflectionProvider(ScriptedLLM([response]))
        )
        agents = [
            Agent("planner", "Task Planner", "Plan."),
            Agent("verifier", "State Verifier", "Verify."),
        ]
        trajectory = Trajectory(
            "role_edge_task",
            handoff_observations=[
                {
                    "from_agent": "planner",
                    "to_agent": "verifier",
                    "evolvable": True,
                }
            ],
        )

        reflection = adapter.reflect(
            "appworld",
            TaskSpec("role_edge_task", "Plan and verify.", []),
            Plan("role_edge_task", []),
            trajectory,
            Evaluation("role_edge_task", 0.0, {}, feedback_available=True),
            agents,
        )

        self.assertEqual(reflection.protocol_updates[0].from_agent, "planner")
        self.assertEqual(reflection.protocol_updates[0].to_agent, "verifier")
        self.assertEqual(adapter.last_diagnostics["normalized_protocol_agent_ref_count"], 1)

    def test_string_protocol_evidence_is_wrapped_without_content_change(self) -> None:
        response = json.dumps(
            {
                "protocol_updates": [
                    {
                        "action": "refine",
                        "from_agent": "planner",
                        "to_agent": "verifier",
                        "reason": "The verifier lacked evidence.",
                        "evidence": "Verifier reported that the source summary was missing.",
                        "proposed_patch": {"instruction": "Include the source summary."},
                    }
                ]
            }
        )
        adapter = CollaborationReflectionAdapter(
            LLMCollaborationReflectionProvider(ScriptedLLM([response]))
        )
        agents = [
            Agent("planner", "Task Planner", "Plan."),
            Agent("verifier", "State Verifier", "Verify."),
        ]

        reflection = adapter.reflect(
            "appworld",
            TaskSpec("evidence_task", "Plan and verify.", []),
            Plan("evidence_task", []),
            Trajectory("evidence_task"),
            Evaluation("evidence_task", 0.0, {}, feedback_available=True),
            agents,
        )

        self.assertEqual(
            reflection.protocol_updates[0].evidence,
            {"observation": "Verifier reported that the source summary was missing."},
        )
        self.assertEqual(adapter.last_diagnostics["normalized_protocol_evidence_count"], 1)

    def test_underspecified_protocol_patch_is_rejected(self) -> None:
        response = json.dumps(
            {
                "protocol_updates": [
                    {
                        "action": "refine",
                        "from_agent": "planner",
                        "to_agent": "verifier",
                        "reason": "Output was truncated.",
                        "evidence": {},
                        "proposed_patch": {"instruction": "After"},
                    }
                ]
            }
        )
        adapter = CollaborationReflectionAdapter(
            LLMCollaborationReflectionProvider(ScriptedLLM([response]))
        )
        reflection = adapter.reflect(
            "appworld",
            TaskSpec("short_patch", "Plan and verify.", []),
            Plan("short_patch", []),
            Trajectory("short_patch"),
            Evaluation("short_patch", 0.0, {}, feedback_available=True),
            [
                Agent("planner", "Task Planner", "Plan."),
                Agent("verifier", "State Verifier", "Verify."),
            ],
        )

        self.assertEqual(reflection.protocol_updates, [])
        self.assertEqual(
            adapter.last_diagnostics["rejected_protocol_updates"][0]["reason"],
            "underspecified_patch",
        )

    def test_reasoning_handoff_is_repaired_and_validated_by_receiver(self) -> None:
        protocol = {
            "protocol_id": "proto_planner_to_verifier_candidate",
            "from_artifact": "artifact_plan",
            "instruction": "State the plan, evidence, and unresolved questions explicitly.",
            "payload_schema": {"required_fields": ["artifact", "summary", "open_questions"]},
        }
        task_spec = TaskSpec(
            "protocol_task",
            "Prepare and verify a concise handoff.",
            [
                Subtask("plan", "Prepare the evidence.", "Task Planner"),
                Subtask("verify", "Verify the evidence.", "State Verifier", dependencies=["plan"]),
            ],
        )
        plan = Plan(
            "protocol_task",
            [
                PlanStep(1, "plan", "planner", None, None, "artifact_plan"),
                PlanStep(
                    2,
                    "verify",
                    "verifier",
                    None,
                    "artifact_plan",
                    "artifact_verify",
                    dependency=["artifact_plan"],
                    protocol_id=protocol["protocol_id"],
                    handoff_instruction=protocol["instruction"],
                    handoff_payload_schema=protocol["payload_schema"],
                    handoff_protocols=[protocol],
                ),
            ],
        )
        llm = ScriptedLLM(
            [
                "The plan is ready but not structured.",
                json.dumps(
                    {
                        "artifact": "Collected evidence: source A.",
                        "summary": "Source A supports the plan.",
                        "open_questions": [],
                    }
                ),
                "The supplied evidence is sufficient.",
            ]
        )
        executor = AppWorldRolloutExecutor(
            [
                Agent("planner", "Task Planner", "Plan from evidence."),
                Agent("verifier", "State Verifier", "Verify evidence."),
            ],
            [],
            llm,
        )

        trajectory = executor.run(ProtocolWorld(), task_spec, plan)

        handoff = json.loads(trajectory.artifacts["artifact_plan"])
        self.assertEqual(handoff["summary"], "Source A supports the plan.")
        self.assertEqual(len(trajectory.protocol_events), 1)
        event = trajectory.protocol_events[0]
        self.assertTrue(event["handoff_valid"])
        self.assertEqual(event["protocol_id"], protocol["protocol_id"])
        self.assertEqual(event["from_agent"], "planner")
        self.assertEqual(event["to_agent"], "verifier")
        self.assertTrue(event["receiver_output_present"])
        self.assertIn("Return JSON only", llm.messages[0][0]["content"])
        self.assertIn("Incoming handoff contracts", llm.messages[2][1]["content"])

    def test_app_executor_serializes_an_outgoing_handoff_envelope(self) -> None:
        protocol = {
            "protocol_id": "proto_executor_to_verifier_candidate",
            "from_artifact": "artifact_execute",
            "instruction": "Provide action evidence for state verification.",
            "payload_schema": {"required_fields": ["evidence", "api_calls", "next_action"]},
        }
        task_spec = TaskSpec(
            "action_protocol_task",
            "Complete the task and verify it.",
            [
                Subtask("execute", "Complete the stateful task.", "App Executor"),
                Subtask("verify", "Verify completion.", "State Verifier", dependencies=["execute"]),
            ],
        )
        plan = Plan(
            "action_protocol_task",
            [
                PlanStep(1, "execute", "executor", None, None, "artifact_execute"),
                PlanStep(
                    2,
                    "verify",
                    "verifier",
                    None,
                    "artifact_execute",
                    "artifact_verify",
                    dependency=["artifact_execute"],
                    handoff_protocols=[protocol],
                ),
            ],
        )
        executor = AppWorldRolloutExecutor(
            [
                Agent("executor", "App Executor", "Execute one safe API action."),
                Agent("verifier", "State Verifier", "Verify state."),
            ],
            [],
            ScriptedLLM(
                [
                    "```python\napis.supervisor.complete_task()\n```",
                    "The state completion evidence is present.",
                ]
            ),
            max_actions=1,
        )

        trajectory = executor.run(ActionProtocolWorld(), task_spec, plan)

        handoff = json.loads(trajectory.artifacts["artifact_execute"])
        self.assertEqual(handoff["summary"], "AppWorld action budget ended before completion.")
        self.assertEqual(handoff["api_calls"], [])
        self.assertEqual(handoff["next_action"], "Verify final AppWorld state.")
        self.assertTrue(trajectory.protocol_events[0]["handoff_valid"])

    def test_invalid_handoff_rejects_candidate_even_when_task_succeeds(self) -> None:
        protocol_id = "proto_planner_to_verifier_candidate"
        updater = CollaborationUpdater()
        updater.memories["appworld"] = CollaborationMemory(
            "appworld",
            {
                "protocol_graph": {
                    protocol_id: {
                        "protocol_id": protocol_id,
                        "from_agent": "planner",
                        "to_agent": "verifier",
                        "status": "candidate",
                        "evidence_task_ids": [],
                        "successful_task_ids": [],
                        "failed_task_ids": [],
                        "pending_validation": True,
                    }
                }
            },
        )
        trajectory = Trajectory(
            "failed_handoff",
            protocol_events=[
                {
                    "protocol_id": protocol_id,
                    "handoff_valid": False,
                    "missing_fields": ["summary"],
                }
            ],
        )

        memory = updater.update(
            "appworld",
            Plan("failed_handoff", []),
            trajectory,
            Evaluation("failed_handoff", 1.0, {}, feedback_available=True),
        )

        candidate = memory.metadata["protocol_graph"][protocol_id]
        self.assertEqual(candidate["status"], "rejected")
        self.assertEqual(candidate["failed_task_ids"], ["failed_handoff"])
        self.assertFalse(candidate["last_handoff_validation"]["valid"])

    def test_valid_handoff_is_not_rejected_by_unrelated_task_failure(self) -> None:
        protocol_id = "proto_planner_to_verifier_candidate"
        updater = CollaborationUpdater()
        updater.memories["appworld"] = CollaborationMemory(
            "appworld",
            {
                "protocol_graph": {
                    protocol_id: {
                        "protocol_id": protocol_id,
                        "from_agent": "planner",
                        "to_agent": "verifier",
                        "status": "candidate",
                        "evidence_task_ids": [],
                        "successful_task_ids": [],
                        "failed_task_ids": [],
                    }
                }
            },
        )
        first = Trajectory(
            "partial_task",
            failures=["An unrelated environment API failed."],
            protocol_events=[{"protocol_id": protocol_id, "handoff_valid": True}],
        )
        memory = updater.update(
            "appworld",
            Plan("partial_task", []),
            first,
            Evaluation("partial_task", 0.3, {}, feedback_available=True),
        )
        candidate = memory.metadata["protocol_graph"][protocol_id]
        self.assertEqual(candidate["status"], "candidate")
        self.assertEqual(candidate["locally_valid_task_ids"], ["partial_task"])
        self.assertEqual(candidate["failed_task_ids"], [])

        second = Trajectory(
            "successful_task",
            protocol_events=[{"protocol_id": protocol_id, "handoff_valid": True}],
        )
        memory = updater.update(
            "appworld",
            Plan("successful_task", []),
            second,
            Evaluation("successful_task", 1.0, {}, feedback_available=True),
        )
        candidate = memory.metadata["protocol_graph"][protocol_id]
        self.assertEqual(candidate["status"], "active")
        self.assertEqual(candidate["task_supported_ids"], ["successful_task"])

    def test_handoff_with_receiver_error_is_inconclusive_not_locally_valid(self) -> None:
        protocol_id = "proto_planner_to_verifier_candidate"
        updater = CollaborationUpdater()
        updater.memories["appworld"] = CollaborationMemory(
            "appworld",
            {
                "protocol_graph": {
                    protocol_id: {
                        "protocol_id": protocol_id,
                        "from_agent": "planner",
                        "to_agent": "verifier",
                        "status": "candidate",
                        "evidence_task_ids": [],
                        "successful_task_ids": [],
                        "failed_task_ids": [],
                    }
                }
            },
        )
        trajectory = Trajectory(
            "receiver_error",
            protocol_events=[
                {
                    "protocol_id": protocol_id,
                    "handoff_valid": True,
                    "received": True,
                    "context_injected": True,
                    "receiver_output_present": True,
                    "receiver_status": "produced_with_errors",
                    "rework_required": True,
                }
            ],
        )

        memory = updater.update(
            "appworld",
            Plan("receiver_error", []),
            trajectory,
            Evaluation("receiver_error", 1.0, {}, feedback_available=True),
        )

        candidate = memory.metadata["protocol_graph"][protocol_id]
        self.assertEqual(candidate["status"], "candidate")
        self.assertEqual(candidate["inconclusive_task_ids"], ["receiver_error"])
        self.assertEqual(candidate.get("locally_valid_task_ids", []), [])


if __name__ == "__main__":
    unittest.main()
