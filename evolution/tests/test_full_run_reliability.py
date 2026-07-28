from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from co_evolution.evolution.collaboration_reflection import (
    CollaborationReflection,
    ProtocolReflection,
)
from co_evolution.evolution.collaboration_updater import CollaborationUpdater
from co_evolution.planning.planner import DAGPlanner
from co_evolution.schemas import (
    Agent,
    CollaborationMemory,
    Evaluation,
    Plan,
    Skill,
    Subtask,
    TaskSpec,
    Trajectory,
)
from co_evolution.skills.failure_bank import FailurePatternBank
from co_evolution.skills.private_bank import PrivateSkillBank
from co_evolution.skills.retriever import SkillRetriever
from co_evolution.skills.shared_bank import SharedSkillBank
from co_evolution.storage.bank_store import BankStore
from co_evolution.storage.task_commit_store import TaskCommitStore


class ProtocolSelectionReliabilityTests(unittest.TestCase):
    def setUp(self) -> None:
        self.agents = [
            Agent("a", "Task Planner", "Plan."),
            Agent("b", "State Verifier", "Verify."),
        ]
        self.assignments = {"prepare": "a", "verify": "b"}
        self.retriever = SkillRetriever(PrivateSkillBank(), SharedSkillBank())

    def _task(self, task_id: str, app: str = "venmo") -> TaskSpec:
        return TaskSpec(
            task_id,
            f"Use {app} to complete the request.",
            [
                Subtask("prepare", "Prepare.", "Task Planner"),
                Subtask("verify", "Verify.", "State Verifier", dependencies=["prepare"]),
            ],
            required_functions=["appworld_planning", "appworld_state_verification"],
            metadata={
                "task_type": "appworld",
                "relevant_apps": [app],
                "operation_type": "mutation",
            },
        )

    def test_protocol_applicability_blocks_cross_app_reuse(self) -> None:
        memory = CollaborationMemory(
            "appworld",
            {
                "protocol_graph": {
                    "simple_note_protocol": {
                        "protocol_id": "simple_note_protocol",
                        "from_agent": "a",
                        "to_agent": "b",
                        "instruction": "Provide the selected note and phone recipient.",
                        "status": "active",
                        "applicability": {
                            "task_types": ["appworld"],
                            "apps_all": ["simple_note", "phone"],
                        },
                    }
                }
            },
        )

        plan = DAGPlanner().build(
            self._task("venmo_task"),
            self.assignments,
            self.agents,
            self.retriever,
            memory,
        )

        self.assertEqual(plan.steps[-1].handoff_protocols, [])

    def test_frozen_evaluation_uses_active_not_candidate(self) -> None:
        memory = CollaborationMemory(
            "appworld",
            {
                "protocol_graph": {
                    "active": {
                        "protocol_id": "active",
                        "from_agent": "a",
                        "to_agent": "b",
                        "instruction": "Provide the currently validated handoff summary.",
                        "status": "active",
                    },
                    "candidate": {
                        "protocol_id": "candidate",
                        "from_agent": "a",
                        "to_agent": "b",
                        "instruction": "Provide a proposed replacement handoff summary.",
                        "status": "candidate",
                        "probe_ready": True,
                    },
                }
            },
        )

        plan = DAGPlanner().build(
            self._task("frozen_task"),
            self.assignments,
            self.agents,
            self.retriever,
            memory,
            allow_protocol_candidates=False,
        )

        self.assertEqual(plan.steps[-1].protocol_id, "active")

    def test_candidate_trial_budget_is_scoped_per_task_family(self) -> None:
        family = "appworld:mutation:venmo"
        memory = CollaborationMemory(
            "appworld",
            {
                "protocol_graph": {
                    "candidate": {
                        "protocol_id": "candidate",
                        "from_agent": "a",
                        "to_agent": "b",
                        "instruction": "Provide a proposed replacement handoff summary.",
                        "status": "candidate",
                        "probe_ready": True,
                        "trial_task_ids_by_family": {family: ["one", "two", "three"]},
                    }
                }
            },
        )

        plan = DAGPlanner().build(
            self._task("four"),
            self.assignments,
            self.agents,
            self.retriever,
            memory,
        )

        self.assertIsNone(plan.steps[-1].protocol_id)

    def test_created_protocol_gets_task_family_applicability(self) -> None:
        updater = CollaborationUpdater()
        task_spec = self._task("source_task", app="simple_note")
        reflection = CollaborationReflection(
            protocol_updates=[
                ProtocolReflection(
                    "create",
                    "a",
                    "b",
                    "The receiver lacked a scoped summary.",
                    {"task_id": "source_task"},
                    {"instruction": "Provide the selected note and unresolved fields explicitly."},
                )
            ]
        )

        memory = updater.update(
            "appworld",
            Plan("source_task", []),
            Trajectory("source_task"),
            Evaluation("source_task", 0.0, {}, feedback_available=True),
            agents=self.agents,
            reflection=reflection,
            task_spec=task_spec,
        )

        protocol = next(iter(memory.metadata["protocol_graph"].values()))
        self.assertEqual(protocol["applicability"]["apps_all"], ["simple_note"])
        self.assertEqual(protocol["applicability"]["operation_types"], ["mutation"])


class PersistenceReliabilityTests(unittest.TestCase):
    def _save(
        self,
        store: BankStore,
        private: PrivateSkillBank,
        transaction_id: str,
        score: float,
    ) -> None:
        store.save(
            private_bank=private,
            shared_bank=SharedSkillBank(),
            failure_bank=FailurePatternBank(),
            collaboration_updater=CollaborationUpdater(),
            transaction_id=transaction_id,
            metadata={"result_row": {"task_id": transaction_id, "task_score": score}},
        )

    def test_duplicate_transaction_is_idempotent(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            store = BankStore(Path(directory) / "banks")
            private = PrivateSkillBank()
            private.add(Skill("one", "One", "private", ["one"], "First procedure.", owner_agent="a"))
            self._save(store, private, "train:one", 1.0)
            private.add(Skill("two", "Two", "private", ["two"], "Second procedure.", owner_agent="a"))
            self._save(store, private, "train:one", 0.0)

            loaded = PrivateSkillBank()
            store.load(
                private_bank=loaded,
                shared_bank=SharedSkillBank(),
                failure_bank=FailurePatternBank(),
                collaboration_updater=CollaborationUpdater(),
            )

            self.assertEqual([skill.id for skill in loaded.all_skills()], ["one"])
            self.assertEqual(
                store.transaction_metadata("train:one")["result_row"]["task_score"],
                1.0,
            )

    def test_corrupt_latest_checkpoint_falls_back_to_known_good(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            store = BankStore(Path(directory) / "banks")
            private = PrivateSkillBank()
            private.add(Skill("one", "One", "private", ["one"], "First procedure.", owner_agent="a"))
            self._save(store, private, "train:one", 1.0)
            private.add(Skill("two", "Two", "private", ["two"], "Second procedure.", owner_agent="a"))
            self._save(store, private, "train:two", 1.0)
            latest = store.checkpoint_root / store.current_path.read_text(encoding="utf-8").strip()
            (latest / "private_skills.json").write_text("{broken", encoding="utf-8")

            loaded = PrivateSkillBank()
            store.load(
                private_bank=loaded,
                shared_bank=SharedSkillBank(),
                failure_bank=FailurePatternBank(),
                collaboration_updater=CollaborationUpdater(),
            )

            self.assertEqual([skill.id for skill in loaded.all_skills()], ["one"])

    def test_task_result_commit_round_trip(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            store = TaskCommitStore(directory)
            row = {"split": "dev", "task_id": "task_1", "task_score": 0.5}
            store.commit("dev", "task_1", row)
            self.assertEqual(store.load("dev", "task_1"), row)
            self.assertEqual(store.committed_task_ids("dev"), {"task_1"})


if __name__ == "__main__":
    unittest.main()
