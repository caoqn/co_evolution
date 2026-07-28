from __future__ import annotations

import json

from co_evolution.agents.role_agent import RoleAgent
from co_evolution.llm.client import LLMClient
from co_evolution.schemas import Agent, Plan, Skill, SkillCall, Subtask, TaskSpec, Trajectory
from co_evolution.tools.file_tools import FileTool
from co_evolution.tools.web_tools import WebTool


class Executor:
    def __init__(
        self,
        agents: list[Agent],
        skills: list[Skill],
        llm_client: LLMClient | None = None,
        file_tool: FileTool | None = None,
        web_tool: WebTool | None = None,
    ) -> None:
        self.agents = {
            agent.id: RoleAgent(agent, llm_client=llm_client, file_tool=file_tool, web_tool=web_tool)
            for agent in agents
        }
        self.skills = {skill.id: skill for skill in skills}

    def run(self, task_spec: TaskSpec, plan: Plan) -> Trajectory:
        subtasks = {subtask.id: subtask for subtask in task_spec.subtasks}
        trajectory = Trajectory(task_id=task_spec.task_id)

        for step in plan.steps:
            subtask: Subtask = subtasks[step.subtask_id]
            agent = self.agents[step.agent_id]
            skill = self.skills.get(step.skill_id) if step.skill_id else None
            dependency_artifacts = {
                artifact: trajectory.artifacts.get(artifact, "")
                for artifact in step.dependency
            }
            missing = [artifact for artifact, value in dependency_artifacts.items() if not value]
            if missing:
                trajectory.failures.append(
                    f"Step {step.subtask_id} started before required artifacts were available: {', '.join(missing)}"
                )
            context = (
                f"Original task:\n{task_spec.raw_task}\n\n"
                f"Dependency artifacts:\n{self._format_artifacts(dependency_artifacts) or 'None'}"
            )
            instructions = self._handoff_instructions(step)
            if instructions:
                context = (
                    f"{context}\n\n"
                    f"Handoff instructions from collaboration memory:\n{instructions}"
                )
            output = agent.run(subtask, skill, context)

            trajectory.skill_calls.append(
                SkillCall(
                    agent_id=step.agent_id,
                    skill_id=step.skill_id,
                    subtask_id=step.subtask_id,
                    input_text=context or task_spec.raw_task,
                    output_text=output,
                )
            )
            trajectory.artifacts[step.output_name] = output
            for artifact in step.dependency:
                payload = dependency_artifacts.get(artifact, "")
                trajectory.downstream_usage[artifact] = trajectory.downstream_usage.get(artifact, 0) + 1
                protocol = self._protocol_for_artifact(step, artifact)
                observation = {
                    "edge_id": f"{self._agent_for_output(plan, artifact)}->{step.agent_id}",
                    "from_artifact": artifact,
                    "from_agent": self._agent_for_output(plan, artifact),
                    "to_agent": step.agent_id,
                    "used_by": step.output_name,
                    "received": bool(payload),
                    "context_injected": True,
                    "receiver_output_present": bool(output),
                    "artifact_summary": payload[:500],
                    "upstream_payload_format": self._payload_format(payload),
                    "protocol_id": protocol.get("protocol_id"),
                    "missing_information": [],
                    "receiver_status": "produced_output" if output.strip() else "empty",
                    "receiver_output_summary": output[:500],
                    "rework_required": not bool(output.strip()),
                    "attribution_status": (
                        "no_direct_failure_observed" if output.strip() else "needs_reflection"
                    ),
                    "evolvable": True,
                }
                trajectory.handoff_observations.append(observation)
                if protocol.get("protocol_id"):
                    trajectory.protocol_events.append(
                        {
                            **observation,
                            "instruction": protocol.get("instruction", ""),
                            "payload_schema": protocol.get("payload_schema", {}),
                            "protocol_status": protocol.get("status"),
                            "selection_mode": protocol.get("selection_mode"),
                            "trial_task_family": protocol.get("trial_task_family"),
                            "payload": {
                                "artifact": payload,
                                "summary": payload[:500],
                                "open_questions": "",
                            },
                            "handoff_valid": bool(payload),
                            "missing_fields": [] if payload else ["artifact"],
                        }
                    )

        trajectory.final_result = "\n".join(trajectory.artifacts.values())
        return trajectory

    def _payload_format(self, content: str) -> str:
        if not content.strip():
            return "empty"
        try:
            payload = json.loads(content)
        except (TypeError, json.JSONDecodeError):
            return "text"
        return "json_object" if isinstance(payload, dict) else "json_non_object"

    def _agent_for_output(self, plan: Plan, output_name: str) -> str:
        for step in plan.steps:
            if step.output_name == output_name:
                return step.agent_id
        return ""

    def _format_artifacts(self, artifacts: dict[str, str]) -> str:
        return "\n\n".join(
            f"[{artifact}]\n{content or 'MISSING'}" for artifact, content in artifacts.items()
        )

    def _handoff_instructions(self, step) -> str:
        protocols = step.handoff_protocols or []
        if protocols:
            return "\n".join(
                f"- From {item.get('from_artifact', 'upstream artifact')}: {item.get('instruction', '')}"
                for item in protocols
                if item.get("instruction")
            )
        return step.handoff_instruction

    def _protocol_for_artifact(self, step, artifact: str) -> dict:
        for protocol in step.handoff_protocols or []:
            if protocol.get("from_artifact") == artifact:
                return protocol
        if step.input_ref == artifact and step.protocol_id:
            return {
                "protocol_id": step.protocol_id,
                "instruction": step.handoff_instruction,
                "payload_schema": step.handoff_payload_schema,
            }
        return {}
