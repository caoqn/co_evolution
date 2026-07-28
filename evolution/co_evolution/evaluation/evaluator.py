from __future__ import annotations

from co_evolution.schemas import Evaluation, Trajectory


class Evaluator:
    """Default evaluator for tasks without ground truth or environment feedback.

    It deliberately does not infer success from whether an agent emitted text.
    """

    def evaluate(self, trajectory: Trajectory) -> Evaluation:
        return Evaluation(
            task_id=trajectory.task_id,
            task_score=0.0,
            subtask_scores={},
            failure_analysis=[],
            feedback_available=False,
            feedback_source="unverified",
        )
