from __future__ import annotations

from co_evolution.schemas import Evaluation, Skill, Trajectory


class SkillReviewer:
    """Creates lightweight skill edit candidates from trajectories."""

    def review(self, trajectory: Trajectory, evaluation: Evaluation) -> list[Skill]:
        candidates: list[Skill] = []
        called_skill_ids = {call.skill_id for call in trajectory.skill_calls if call.skill_id}
        uncovered_calls = [call for call in trajectory.skill_calls if call.skill_id is None]
        for call in uncovered_calls:
            if evaluation.task_score < 0.65:
                continue
            candidates.append(
                Skill(
                    id=f"candidate_{trajectory.task_id}_{call.agent_id}",
                    name=f"Private skill candidate for {call.agent_id}",
                    scope="candidate",
                    trigger=["uncovered_function"],
                    procedure=(
                        "Distill the successful base-prompt behavior into a reusable "
                        "role-private procedure."
                    ),
                    status="pending",
                    success_cases=[trajectory.task_id],
                    metadata={
                        "owner_agent": call.agent_id,
                        "subtask_id": call.subtask_id,
                        "called_skill_ids": sorted(called_skill_ids),
                    },
                )
            )
        return candidates

    def review_failures(self, trajectory: Trajectory, evaluation: Evaluation) -> list[Skill]:
        if not evaluation.feedback_available:
            return []
        if evaluation.task_score >= 0.6 and not trajectory.failures:
            return []
        reasons = evaluation.failure_analysis or trajectory.failures or ["unknown_failure"]
        return [
            Skill(
                id=f"failure_{trajectory.task_id}_{index}",
                name=f"Failure pattern: {reason}",
                scope="failure_pattern",
                trigger=[reason],
                procedure="Avoid repeating this failure pattern in similar future tasks.",
                status="active",
                failure_cases=[trajectory.task_id],
            )
            for index, reason in enumerate(reasons, start=1)
        ]
