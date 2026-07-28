from __future__ import annotations

from co_evolution.evolution.probe_validator import ProbeValidator
from co_evolution.evolution.skill_content_editor import SkillContentEditor
from co_evolution.evolution.self_experience_adapter import SelfExperienceAdapter
from co_evolution.evolution.skill_updater import SkillUpdater
from co_evolution.schemas import Agent, Evaluation, Skill, SkillCall, Subtask, Trajectory
from co_evolution.skills.failure_bank import FailurePatternBank
from co_evolution.skills.private_bank import PrivateSkillBank
from co_evolution.skills.retriever import SkillRetriever
from co_evolution.skills.reviewer import SkillReviewer
from co_evolution.skills.shared_bank import SharedSkillBank


class StaticReflectionProvider:
    def __init__(self, payloads: list[dict[str, object]]) -> None:
        self.payloads = list(payloads)

    def reflect(self, call, trajectory, skill):
        return self.payloads.pop(0) if self.payloads else None


class RecordingReflectionProvider(StaticReflectionProvider):
    def __init__(self, payloads: list[dict[str, object]]) -> None:
        super().__init__(payloads)
        self.calls: list[str] = []

    def reflect(self, call, trajectory, skill):
        self.calls.append(call.subtask_id)
        return super().reflect(call, trajectory, skill)


def _payload(action: str, *, target: str = "skill", patch: dict[str, object] | None = None) -> dict[str, object]:
    return {
        "action": action,
        "target": target,
        "issue_type": "missing_verification",
        "reason": "The handoff needs verifiable source evidence.",
        "evidence": {"observation": "Downstream work could not verify the source."},
        "applicability": {"role": "web_agent", "preconditions": ["web access"]},
        "proposed_patch": patch or {},
    }


def _updater(payloads: list[dict[str, object]], shared_skill: Skill | None = None) -> SkillUpdater:
    return SkillUpdater(
        private_bank=PrivateSkillBank(),
        shared_bank=SharedSkillBank([shared_skill] if shared_skill else []),
        reviewer=SkillReviewer(),
        validator=ProbeValidator(),
        failure_bank=FailurePatternBank(),
        self_experience_adapter=SelfExperienceAdapter(StaticReflectionProvider(payloads)),
    )


def test_no_agent_reflection_does_not_update_skill() -> None:
    skill = Skill("skill_web", "Web Search", "shared", ["web_search"], "Search broadly.")
    updater = _updater([], skill)
    trajectory = Trajectory(task_id="task1", skill_calls=[SkillCall("web_agent", "skill_web", "s1", "input", "output")])

    record = updater.update(trajectory, Evaluation("task1", 0.1, {"s1": 0.1}, ["subtask_failed"]))

    assert record.skill_edits == []
    assert skill.procedure == "Search broadly."


def test_legacy_string_procedure_is_normalized_to_addressable_steps() -> None:
    skill = Skill("skill_web", "Web Search", "shared", ["web_search"], "Search broadly.\nVerify sources.")

    assert [(step.step_id, step.instruction) for step in skill.procedure_steps] == [
        ("step_1", "Search broadly."),
        ("step_2", "Verify sources."),
    ]


def test_canonical_reflection_patch_uses_add_only() -> None:
    payload = {
        "action": "create",
        "issue_type": "missing_procedure_step",
        "reason": "Evidence needs a reusable capture step.",
        "evidence": {"observation": "A source quote was missing."},
        "applicability": {"role": "web_agent"},
        "patch": {
            "add": {
                "trigger": ["web_research"],
                "procedure_steps": [{"step_id": "capture_quote", "instruction": "Capture a supporting quote."}],
                "failure_guards": ["Do not cite an unsupported claim."],
            }
        },
    }
    updater = _updater([payload])
    updater.update(
        Trajectory("task1", skill_calls=[SkillCall("web_agent", None, "s1", "input", "output")]),
        Evaluation("task1", 0.0, {}),
    )

    skill = updater.private_bank.all_skills()[0]
    reflection = skill.metadata["self_experience"]
    assert "patch" in reflection
    assert "proposed_patch" not in reflection
    assert skill.procedure_steps[0].step_id == "capture_quote"
    assert skill.success_cases == []
    assert skill.metadata["unvalidated_task_ids"] == ["task1"]
    assert skill.metadata["failure_derived"] is True


def test_create_uses_complete_llm_candidate_skill_spec() -> None:
    payload = {
        "action": "create",
        "issue_type": "missing_skill",
        "reason": "The agent performed a reusable verification workflow without a skill.",
        "evidence": {"observation": "Two claims needed source capture."},
        "applicability": {"role": "web_agent"},
        "patch": {"add": {}},
        "candidate_skill": {
            "name": "Web Evidence Verification",
            "applicability": {"role": "web_agent", "preconditions": ["web_access"]},
            "trigger": ["fact_verification"],
            "procedure_steps": [
                {"step_id": "retrieve", "instruction": "Find an authoritative source."},
                {"step_id": "ground", "instruction": "Record a quote and URL for every claim."},
            ],
            "input_schema": {"required": ["claim"]},
            "output_schema": {"required": ["claim", "source_url", "quote"]},
            "failure_guards": ["Do not hand off unsupported claims."],
        },
    }
    updater = _updater([payload])
    updater.update(
        Trajectory("task1", skill_calls=[SkillCall("web_agent", None, "s1", "input", "output")]),
        Evaluation("task1", 0.0, {}),
    )

    skill = updater.private_bank.all_skills()[0]
    assert skill.name == "Web Evidence Verification"
    assert skill.applicability["preconditions"] == ["web_access"]
    assert skill.output_schema["required"][-1] == "quote"
    assert [step.step_id for step in skill.procedure_steps] == ["retrieve", "ground"]
    assert skill.metadata["creation_source"] == "llm_candidate_skill_spec"


def test_agent_skill_reflection_rejects_non_skill_legacy_target() -> None:
    skill = Skill("skill_web", "Web Search", "shared", ["web_search"], "Search broadly.")
    payload = _payload("refine", target="protocol", patch={"instruction": "Give the writer sources."})
    updater = _updater([payload], skill)
    trajectory = Trajectory(task_id="task1", skill_calls=[SkillCall("web_agent", "skill_web", "s1", "input", "output")])

    record = updater.update(trajectory, Evaluation("task1", 0.1, {"s1": 0.1}))

    assert record.skill_edits == []
    assert skill.procedure == "Search broadly."


def test_structured_refine_updates_aligned_skill_fields() -> None:
    skill = Skill("skill_web", "Web Search", "shared", ["web_search"], "Search broadly.")
    patch = {
        "set": {"output_schema": {"required_fields": ["claim", "source_url", "quote"]}},
        "add": {
            "trigger": ["factual_answer"],
            "procedure_steps": [
                {"step_id": "record_evidence", "instruction": "Record a source URL and supporting quote before handoff."}
            ],
            "failure_guards": ["Do not hand off unsupported factual claims."],
        },
    }
    updater = _updater([_payload("refine", patch=patch)], skill)
    trajectory = Trajectory(task_id="task1", skill_calls=[SkillCall("web_agent", "skill_web", "s1", "input", "output")])

    record = updater.update(trajectory, Evaluation("task1", 0.1, {"s1": 0.1}))

    assert "factual_answer" in skill.trigger
    assert skill.output_schema["required_fields"][-1] == "quote"
    assert [step.instruction for step in skill.procedure_steps] == [
        "Search broadly.",
        "Record a source URL and supporting quote before handoff.",
    ]
    assert skill.procedure_steps[-1].step_id == "record_evidence"
    assert skill.failure_guards == ["Do not hand off unsupported factual claims."]
    assert "skill_web" in record.refined_skills


def test_candidate_requires_two_structured_reflections_before_activation() -> None:
    patch = {
        "set": {"name": "Cite Web Evidence", "applicability": {"role": "web_agent"}},
        "add": {
            "trigger": ["web_research"],
            "procedure_steps": [{"step_id": "capture_quote", "instruction": "Capture the supporting quote with each claim."}],
            "failure_guards": ["Do not infer unsupported facts."],
        },
    }
    updater = _updater([_payload("create", patch=patch), _payload("create", patch=patch)])
    for task_id in ["task1", "task2"]:
        updater.update(
            Trajectory(task_id=task_id, skill_calls=[SkillCall("web_agent", None, "different_subtask", "input", "output")]),
            Evaluation(task_id, 1.0, {"different_subtask": 1.0}, feedback_available=True, feedback_source="test"),
        )

    skill = updater.private_bank.all_skills()[0]
    assert skill.status == "active"
    assert skill.metadata["evidence_count"] == 2
    assert skill.trigger == ["web_research"]


def test_unverified_candidate_skill_does_not_activate() -> None:
    patch = {
        "set": {"name": "Cite Web Evidence", "applicability": {"role": "web_agent"}},
        "add": {
            "trigger": ["web_research"],
            "procedure_steps": [{"step_id": "capture_quote", "instruction": "Capture a supporting quote."}],
        },
    }
    updater = _updater([_payload("create", patch=patch), _payload("create", patch=patch)])
    for task_id in ["task1", "task2"]:
        updater.update(
            Trajectory(task_id=task_id, skill_calls=[SkillCall("web_agent", None, "s1", "input", "output")]),
            Evaluation(task_id, 0.0, {}),
        )

    skill = updater.private_bank.all_skills()[0]
    assert skill.status == "pending"
    assert skill.metadata["evidence_count"] == 0
    assert skill.metadata["pending_validation"] is True


def test_agent_can_retire_skill_without_score_trigger() -> None:
    skill = Skill("skill_web", "Web Search", "shared", ["web_search"], "Search broadly.")
    updater = _updater([_payload("retire")], skill)
    trajectory = Trajectory(task_id="task1", skill_calls=[SkillCall("web_agent", "skill_web", "s1", "input", "output")])

    updater.update(trajectory, Evaluation("task1", 1.0, {"s1": 1.0}))

    assert skill.status == "deprecated"
    assert skill.metadata["lifecycle_status"] == "deprecated"
    assert SkillRetriever(updater.private_bank, updater.shared_bank).select(
        Agent("web_agent", "Web Agent", "web"),
        Subtask("s1", "search", "Web Agent", ["web_search"]),
    ) is None


def test_skill_content_editor_never_calls_llm_to_rewrite_skill() -> None:
    class ExplodingLLM:
        def chat(self, *args, **kwargs):
            raise AssertionError("SkillContentEditor must not call an LLM")

    skill = Skill("skill_web", "Web Search", "shared", ["web_search"], "Search broadly.")
    edit = type("Edit", (), {"proposed_patch": {"add": {"failure_guards": ["Require a source."]}}})()
    revised = SkillContentEditor(ExplodingLLM()).rewrite(skill, edit, Trajectory("task"), Evaluation("task", 0.0, {}))

    assert revised.failure_guards == ["Require a source."]


def test_failed_environment_reflects_every_participating_agent() -> None:
    provider = RecordingReflectionProvider([_payload("refine")])
    skill = Skill("skill_exec", "Execute", "shared", ["execute"], "Execute safely.")
    updater = SkillUpdater(
        private_bank=PrivateSkillBank(), shared_bank=SharedSkillBank([skill]), reviewer=SkillReviewer(),
        validator=ProbeValidator(), failure_bank=FailurePatternBank(),
        self_experience_adapter=SelfExperienceAdapter(provider),
    )
    trajectory = Trajectory(
        "task1",
        skill_calls=[
            SkillCall("planner", "skill_exec", "plan", "input", "output"),
            SkillCall("executor", "skill_exec", "execute", "input", "output"),
            SkillCall("verifier", "skill_exec", "verify", "input", "output"),
        ],
        failures=["environment_failed"],
        metadata={"execution_critical_subtask_ids": ["execute"]},
    )
    updater.update(
        trajectory,
        Evaluation("task1", 0.0, {}, feedback_available=True, feedback_source="environment"),
    )

    assert provider.calls == ["plan", "execute", "verify"]


def test_successful_seed_execution_can_propose_a_retrievable_specialization() -> None:
    payload = {
        "action": "create",
        "issue_type": "successful_uncovered_behavior",
        "reason": "The generic execution procedure needed a reusable query-specific sequence.",
        "evidence": {"observation": "The environment evaluator marked the task complete."},
        "applicability": {"role": "App Executor"},
        "patch": {"add": {}},
        "candidate_skill": {
            "name": "Spotify library query",
            "applicability": {"role": "App Executor"},
            "trigger": ["spotify_library_query"],
            "procedure_steps": [{"step_id": "query", "instruction": "Query the library and select the requested item."}],
            "input_schema": {"instruction": "string"},
            "output_schema": {"answer": "string"},
            "failure_guards": ["Do not submit an answer without an observed result."],
        },
    }
    provider = RecordingReflectionProvider([payload])
    seed = Skill(
        "appworld_execution", "AppWorld Safe Execution", "shared", ["appworld_api_execution"],
        "Make one safe API action.", metadata={"seed_skill": True},
    )
    updater = SkillUpdater(
        private_bank=PrivateSkillBank(), shared_bank=SharedSkillBank([seed]), reviewer=SkillReviewer(),
        validator=ProbeValidator(), failure_bank=FailurePatternBank(),
        self_experience_adapter=SelfExperienceAdapter(provider),
    )
    trajectory = Trajectory(
        "task1", skill_calls=[SkillCall("executor", seed.id, "execute", "input", "output")],
        metadata={"execution_critical_subtask_ids": ["execute"]},
    )

    updater.update(trajectory, Evaluation("task1", 1.0, {"execute": 1.0}, feedback_available=True))

    candidate = updater.private_bank.all_skills()[0]
    assert provider.calls == ["execute"]
    assert candidate.status == "pending"
    assert "appworld_api_execution" in candidate.trigger


def _strict_evidence(*facts: tuple[str, str], assessment: str) -> dict[str, object]:
    return {
        "trajectory_facts": [{"source": source, "fact": fact} for source, fact in facts],
        "skill_assessment": assessment,
    }


def test_failed_uncovered_critical_call_can_propose_private_candidate() -> None:
    payload = {
        "decision": "propose",
        "issue_type": "coverage_gap",
        "reason": "The failed collection update reveals a reusable coverage procedure.",
        "evidence": _strict_evidence(
            ("environment", "Only one collection item was changed before verification stopped."),
            ("evaluator", "The evaluator reported that collection-wide coverage was not established."),
            assessment="No selected skill covered enumerating, filtering, and verifying a collection-wide update.",
        ),
        "applicability": {"role": "executor"},
        "patch": {"add": {}},
        "candidate_skill": {
            "name": "Verify collection-wide mutation coverage",
            "applicability": {"role": "executor"},
            "trigger": ["collection_wide_mutation"],
            "procedure_steps": [
                {"step_id": "enumerate", "instruction": "Enumerate the relevant collection before mutating it."},
                {"step_id": "verify", "instruction": "Verify that every eligible item was updated before completion."},
            ],
            "input_schema": {"task": "string"},
            "output_schema": {"coverage": "string"},
            "failure_guards": ["Do not finalize after updating only one unverified item."],
        },
    }
    provider = RecordingReflectionProvider([payload])
    updater = SkillUpdater(
        private_bank=PrivateSkillBank(), shared_bank=SharedSkillBank(), reviewer=SkillReviewer(),
        validator=ProbeValidator(), failure_bank=FailurePatternBank(),
        self_experience_adapter=SelfExperienceAdapter(provider),
    )
    trajectory = Trajectory(
        "failed_uncovered",
        skill_calls=[SkillCall("executor", None, "execute", "input", "output")],
        failures=["collection_not_fully_updated"],
        metadata={"execution_critical_subtask_ids": ["execute"]},
    )
    record = updater.update(trajectory, Evaluation("failed_uncovered", 0.0, {}, feedback_available=True))

    assert provider.calls == ["execute"]
    assert record.skill_edits[0].status == "accepted"
    candidate = updater.private_bank.all_skills()[0]
    assert candidate.status == "pending"
    assert candidate.success_cases == []
    assert candidate.metadata["failure_derived"] is True
    assert candidate.metadata["failure_support_task_ids"] == ["failed_uncovered"]
    assert candidate.metadata["support_count"] == 1
    assert candidate.metadata["probe_ready"] is True


def test_strict_decision_without_trajectory_evidence_is_rejected_and_auditable() -> None:
    payload = {
        "decision": "propose",
        "issue_type": "coverage_gap",
        "reason": "This seems like a reusable skill that should be added.",
        "evidence": {"skill_assessment": "A skill might help in similar tasks."},
        "applicability": {"role": "executor"},
        "patch": {"add": {}},
        "candidate_skill": {
            "name": "Unsupported candidate",
            "applicability": {"role": "executor"},
            "trigger": ["collection_wide_mutation"],
            "procedure_steps": [{"step_id": "one", "instruction": "Do the task carefully."}],
            "input_schema": {}, "output_schema": {}, "failure_guards": [],
        },
    }
    updater = _updater([payload])
    record = updater.update(
        Trajectory("unsupported", skill_calls=[SkillCall("executor", None, "execute", "input", "output")]),
        Evaluation("unsupported", 0.0, {}, feedback_available=True),
    )

    assert record.skill_edits[0].status == "rejected"
    assert "trajectory fact" in record.skill_edits[0].rejection_reason
    assert record.metadata["rejected_skill_decisions"][0]["reason"]
    assert updater.private_bank.all_skills() == []


def test_keep_on_failed_task_does_not_pollute_skill_success_cases() -> None:
    skill = Skill("skill_web", "Web Search", "shared", ["web_search"], "Search broadly.")
    payload = {
        "decision": "keep",
        "issue_type": "out_of_skill_failure",
        "reason": "The selected skill already covered source retrieval; the failure occurred downstream.",
        "evidence": _strict_evidence(
            ("agent_output", "The agent returned a source URL and supporting quote."),
            assessment="The selected Web Search skill already requires source retrieval and evidence capture.",
        ),
        "applicability": {"role": "web_agent"},
        "patch": {"add": {}},
    }
    updater = _updater([payload], skill)
    record = updater.update(
        Trajectory("failed_keep", skill_calls=[SkillCall("web_agent", skill.id, "search", "input", "output")]),
        Evaluation("failed_keep", 0.0, {}, feedback_available=True),
    )

    assert record.skill_edits[0].status == "accepted"
    assert skill.success_cases == []
    assert skill.metadata["reviewed_failure_task_ids"] == ["failed_keep"]
