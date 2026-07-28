from __future__ import annotations

from co_evolution.pipeline import CoEvolutionPipeline
from co_evolution.schemas import Agent, Skill


def test_pipeline_smoke_exposes_guidance_and_memory_outputs(tmp_path) -> None:
    pipeline = CoEvolutionPipeline(
        agents=[
            Agent(id="coordinator", role="Coordinator Agent", profile="coordinate"),
        ],
        seed_skills=[
            Skill(
                id="general_reasoning",
                name="General Reasoning",
                scope="shared",
                trigger=["general_reasoning"],
                procedure="Reason over the task and produce a concise artifact.",
            )
        ],
        output_dir=tmp_path,
    )

    result = pipeline.run_task("Summarize this simple task.", task_type="smoke", update=True)

    assert "assignment_metadata" in result
    assert result["assignment_metadata"]["used_template_prior"] is False
    assert result["skill_evolution"].metadata["skill_edit_counts"]
    assert result["collaboration_memory"] is not None
    assert "general_skills" in result["skillmaster_bank"]
