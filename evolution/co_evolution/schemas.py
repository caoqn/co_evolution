"""Core data structures for the co-evolution framework."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Iterable, Literal


SkillScope = Literal["private", "shared", "candidate", "failure_pattern"]
SkillStatus = Literal["active", "pending", "rejected", "deprecated"]
SkillEditAction = Literal["create", "refine", "retain", "retire", "promote"]
SkillEditStatus = Literal["proposed", "accepted", "pending", "rejected"]


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def to_dict(value: Any) -> dict[str, Any]:
    return asdict(value)


@dataclass
class ProcedureStep:
    """A stable, addressable unit in a skill procedure."""

    step_id: str
    instruction: str


def normalize_procedure_steps(
    values: Iterable[ProcedureStep | dict[str, Any] | str] | None,
    fallback_procedure: str = "",
) -> list[ProcedureStep]:
    """Read legacy string steps while persisting the canonical object form."""
    source = list(values or [])
    if not source and fallback_procedure.strip():
        source = [line.strip() for line in fallback_procedure.splitlines() if line.strip()]
    steps: list[ProcedureStep] = []
    used_ids: set[str] = set()
    for index, value in enumerate(source, start=1):
        if isinstance(value, ProcedureStep):
            step_id, instruction = value.step_id, value.instruction
        elif isinstance(value, dict):
            step_id = str(value.get("step_id", "")).strip()
            instruction = str(value.get("instruction", "")).strip()
        else:
            step_id, instruction = "", str(value).strip()
        if not instruction:
            continue
        base_id = step_id or f"step_{index}"
        unique_id = base_id
        suffix = 2
        while unique_id in used_ids:
            unique_id = f"{base_id}_{suffix}"
            suffix += 1
        used_ids.add(unique_id)
        steps.append(ProcedureStep(step_id=unique_id, instruction=instruction))
    return steps


def procedure_text(steps: Iterable[ProcedureStep]) -> str:
    return "\n".join(step.instruction for step in steps)


@dataclass
class Agent:
    id: str
    role: str
    profile: str
    private_skill_ids: list[str] = field(default_factory=list)
    memory: dict[str, Any] = field(default_factory=dict)
    collaboration_profile: dict[str, Any] = field(default_factory=dict)
    capabilities: list[str] = field(default_factory=list)


@dataclass
class Skill:
    id: str
    name: str
    scope: SkillScope
    trigger: list[str]
    procedure: str
    owner_agent: str | None = None
    input_schema: dict[str, Any] = field(default_factory=dict)
    output_schema: dict[str, Any] = field(default_factory=dict)
    applicability: dict[str, Any] = field(default_factory=dict)
    procedure_steps: list[ProcedureStep] = field(default_factory=list)
    failure_guards: list[str] = field(default_factory=list)
    status: SkillStatus = "active"
    success_cases: list[str] = field(default_factory=list)
    failure_cases: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.procedure_steps = normalize_procedure_steps(self.procedure_steps, self.procedure)
        self.procedure = procedure_text(self.procedure_steps) or self.procedure.strip()


@dataclass
class Subtask:
    id: str
    description: str
    required_role: str
    required_functions: list[str] = field(default_factory=list)
    dependencies: list[str] = field(default_factory=list)


@dataclass
class TaskSpec:
    task_id: str
    raw_task: str
    subtasks: list[Subtask]
    required_roles: list[str] = field(default_factory=list)
    required_functions: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class PlanStep:
    step: int
    subtask_id: str
    agent_id: str
    skill_id: str | None
    input_ref: str | None
    output_name: str
    dependency: list[str] = field(default_factory=list)
    protocol_id: str | None = None
    handoff_instruction: str = ""
    handoff_payload_schema: dict[str, Any] = field(default_factory=dict)
    handoff_protocols: list[dict[str, Any]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class Plan:
    task_id: str
    steps: list[PlanStep]
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class SkillCall:
    agent_id: str
    skill_id: str | None
    subtask_id: str
    input_text: str
    output_text: str
    timestamp: str = field(default_factory=now_iso)


@dataclass
class Trajectory:
    task_id: str
    messages: list[dict[str, str]] = field(default_factory=list)
    skill_calls: list[SkillCall] = field(default_factory=list)
    artifacts: dict[str, str] = field(default_factory=dict)
    handoff_observations: list[dict[str, Any]] = field(default_factory=list)
    protocol_events: list[dict[str, Any]] = field(default_factory=list)
    environment_events: list[dict[str, Any]] = field(default_factory=list)
    final_result: str = ""
    failures: list[str] = field(default_factory=list)
    downstream_usage: dict[str, int] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class Evaluation:
    task_id: str
    task_score: float
    subtask_scores: dict[str, float]
    failure_analysis: list[str] = field(default_factory=list)
    feedback_available: bool = False
    feedback_source: str = "unverified"
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class CollaborationMemory:
    task_type: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class SkillEvolutionRecord:
    """Skill lifecycle changes accepted from self-experience proposals."""

    task_id: str
    retained_skills: list[str] = field(default_factory=list)
    refined_skills: dict[str, str] = field(default_factory=dict)
    accepted_private_skills: list[Skill] = field(default_factory=list)
    shared_promotions: list[Skill] = field(default_factory=list)
    failure_patterns: list[Skill] = field(default_factory=list)
    skill_edits: list["SkillEditProposal"] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class SkillEditProposal:
    """A structured skill change proposed from agent self-experience."""

    action: SkillEditAction
    agent_id: str
    evidence_task_id: str
    target_skill_id: str | None = None
    candidate_skill: Skill | None = None
    proposed_patch: dict[str, Any] = field(default_factory=dict)
    evidence: dict[str, Any] = field(default_factory=dict)
    probe_tasks: list[str] = field(default_factory=list)
    status: SkillEditStatus = "proposed"
    rejection_reason: str = ""
