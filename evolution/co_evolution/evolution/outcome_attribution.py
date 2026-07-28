from __future__ import annotations

from typing import Any

from co_evolution.schemas import Evaluation, Trajectory


SUCCESS_THRESHOLD = 0.65

_INFRASTRUCTURE_MARKERS = (
    "api key",
    "connection error",
    "connection reset",
    "network error",
    "provider unavailable",
    "rate limit",
    "request timed out",
    "service unavailable",
    "timeout contacting",
    "llm request failed",
)
_LLM_FORMAT_MARKERS = (
    "empty llm response",
    "empty model response",
    "invalid json",
    "no_json_object",
    "non_object_json",
    "parse error",
    "response was truncated",
    "valid_json_object",
)
_PLANNING_MARKERS = (
    "decomposition failed",
    "invalid dependency",
    "no executable plan",
    "planner failed",
    "planning failed",
)


def assess_evolution_outcome(
    trajectory: Trajectory,
    evaluation: Evaluation,
) -> dict[str, Any]:
    """Classify whether a rollout is valid evidence for each evolution layer."""

    explicit = str(evaluation.metadata.get("failure_category", "")).strip().lower()
    supported = {
        "task_success",
        "execution_failure",
        "skill_failure",
        "handoff_failure",
        "planning_failure",
        "llm_format_failure",
        "infrastructure_failure",
        "unverified",
    }
    succeeded = (
        evaluation.feedback_available
        and evaluation.task_score >= SUCCESS_THRESHOLD
        and not trajectory.failures
    )
    if explicit in {"llm_format_failure", "infrastructure_failure"}:
        category = explicit
    elif succeeded:
        category = "task_success"
    elif not evaluation.feedback_available:
        category = "unverified"
    elif explicit in supported:
        category = explicit
    else:
        category = _infer_failure_category(trajectory, evaluation)

    rollout_valid = category not in {
        "unverified",
        "llm_format_failure",
        "infrastructure_failure",
    }
    assessment = {
        "category": category,
        "task_succeeded": succeeded,
        "rollout_valid": rollout_valid,
        # Unverified rollouts may produce pending proposals, but cannot validate or
        # promote them because task_succeeded remains false and feedback is absent.
        "skill_learning_eligible": category
        in {"task_success", "execution_failure", "skill_failure", "unverified"},
        "collaboration_learning_eligible": category
        in {"task_success", "execution_failure", "handoff_failure", "unverified"},
        "feedback_source": evaluation.feedback_source,
    }
    trajectory.metadata["evolution_outcome"] = dict(assessment)
    return assessment


def _infer_failure_category(trajectory: Trajectory, evaluation: Evaluation) -> str:
    evidence = "\n".join(
        [
            *[str(item) for item in trajectory.failures],
            *[str(item) for item in evaluation.failure_analysis],
            *[
                str(event.get("output", ""))
                for event in trajectory.environment_events
                if isinstance(event, dict)
            ],
        ]
    ).lower()
    if any(marker in evidence for marker in _INFRASTRUCTURE_MARKERS):
        return "infrastructure_failure"
    if any(marker in evidence for marker in _LLM_FORMAT_MARKERS):
        return "llm_format_failure"
    if any(marker in evidence for marker in _PLANNING_MARKERS):
        return "planning_failure"
    if _has_observed_handoff_failure(trajectory):
        return "handoff_failure"
    if "skill" in evidence and trajectory.skill_calls:
        return "skill_failure"
    return "execution_failure"


def _has_observed_handoff_failure(trajectory: Trajectory) -> bool:
    for event in trajectory.protocol_events:
        if not isinstance(event, dict):
            continue
        missing = event.get("missing_fields") or event.get("missing_information") or []
        if event.get("handoff_valid") is False:
            return True
        if event.get("rework_required") and missing:
            return True
    return False
