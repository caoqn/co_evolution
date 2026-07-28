from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from co_evolution import CoEvolutionPipeline
from co_evolution.schemas import Agent, Skill


def build_agents() -> list[Agent]:
    return [
        Agent("coordinator_agent", "Coordinator Agent", "Decompose tasks and coordinate role agents."),
        Agent("reading_agent", "Reading Agent", "Understand documents and extract evidence."),
        Agent("data_agent", "Data Agent", "Analyze tables, metrics, and trends."),
        Agent("coding_agent", "Coding Agent", "Write, inspect, and repair code."),
        Agent("writing_agent", "Writing Agent", "Synthesize outputs into clear reports."),
        Agent("verification_agent", "Verification Agent", "Check results and flag risks."),
    ]


def build_seed_skills() -> list[Skill]:
    return [
        Skill(
            id="task_decomposition",
            name="Task Decomposition",
            scope="shared",
            trigger=["task_planning"],
            procedure="Split a complex task into role-addressable subtasks.",
        ),
        Skill(
            id="evidence_extraction",
            name="Evidence Extraction",
            scope="shared",
            trigger=["semantic_parsing", "evidence_extraction"],
            procedure="Extract source-backed claims and supporting evidence.",
        ),
        Skill(
            id="table_analysis",
            name="Table Analysis",
            scope="shared",
            trigger=["table_analysis", "trend_comparison"],
            procedure="Analyze structured results and identify trends.",
        ),
        Skill(
            id="report_writing",
            name="Report Writing",
            scope="shared",
            trigger=["report_writing", "summarization"],
            procedure="Synthesize intermediate artifacts into a concise report.",
        ),
        Skill(
            id="answer_checking",
            name="Answer Checking",
            scope="shared",
            trigger=["verification", "test_execution"],
            procedure="Check final output against the task requirements.",
        ),
    ]


def main() -> None:
    pipeline = CoEvolutionPipeline(build_agents(), build_seed_skills())
    result = pipeline.run_task(
        "阅读一篇论文并提取核心观点；分析其中的实验表格；写出审稿式评价；最后检查结论是否充分。",
        task_type="paper_review",
    )

    task_spec = result["task_spec"]
    plan = result["plan"]
    evaluation = result["evaluation"]
    assignment_metadata = result["assignment_metadata"]

    print(f"Task: {task_spec.task_id}")
    print("Plan:")
    for step in plan.steps:
        print(f"  {step.step}. {step.agent_id} -> {step.skill_id or 'base_prompt'}")
    print(f"Task score: {evaluation.task_score:.2f}")
    print(f"Team template: {assignment_metadata.get('selected_template_id') or 'fallback assignment'}")


if __name__ == "__main__":
    main()
