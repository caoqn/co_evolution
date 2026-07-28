from __future__ import annotations

from co_evolution.schemas import Agent, Skill, Subtask
from co_evolution.llm.client import LLMClient
from co_evolution.tools.file_tools import FileTool
from co_evolution.tools.web_tools import WebTool


class BaseAgent:
    def __init__(
        self,
        spec: Agent,
        llm_client: LLMClient | None = None,
        file_tool: FileTool | None = None,
        web_tool: WebTool | None = None,
    ) -> None:
        self.spec = spec
        self.llm_client = llm_client
        self.file_tool = file_tool
        self.web_tool = web_tool

    def run(self, subtask: Subtask, skill: Skill | None, context: str) -> str:
        if self.llm_client:
            return self._run_with_llm(subtask, skill, context)
        skill_name = skill.name if skill else "base_prompt"
        return (
            f"[{self.spec.role}] handled {subtask.id} with {skill_name}. "
            f"Subtask: {subtask.description}. Context: {context or 'none'}"
        )

    def _run_with_llm(self, subtask: Subtask, skill: Skill | None, context: str) -> str:
        skill_text = (
            f"Skill: {skill.name}\nTrigger: {', '.join(skill.trigger)}\nProcedure: {skill.procedure}"
            if skill
            else "No selected skill. Use your base role prompt."
        )
        tool_context = self._tool_context(context)
        messages = [
            {
                "role": "system",
                "content": (
                    f"You are {self.spec.id}, role: {self.spec.role}.\n"
                    f"Profile:\n{self.spec.profile[:4000]}\n\n"
                    f"{self._role_instruction()}"
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Subtask ID: {subtask.id}\n"
                    f"Subtask: {subtask.description}\n"
                    f"Required functions: {', '.join(subtask.required_functions)}\n\n"
                    f"{skill_text}\n\n"
                    f"Context from previous agents:\n{context or 'None'}\n\n"
                    f"Tool context:\n{tool_context or 'None'}\n\n"
                    "Return the artifact this role should hand off to the next agent."
                ),
            },
        ]
        return self.llm_client.chat(messages, temperature=0.2, max_tokens=1024)

    def _tool_context(self, context: str) -> str:
        if self.spec.role == "File Agent" and self.file_tool:
            return self.file_tool.extract_from_context(context)
        if self.spec.role == "Web Agent" and self.web_tool:
            return self.web_tool.search_from_context(context)
        return ""

    def _role_instruction(self) -> str:
        if self.spec.role == "Coordinator Agent":
            return (
                "For this prototype, do not output executable tool calls. "
                "Return a concise dispatch artifact that preserves the original question, "
                "states whether file/web work is needed, and tells the next specialist what fact to produce."
            )
        if self.spec.role == "File Agent":
            return (
                "Use the provided Tool context as file evidence. Do not output tool calls. "
                "Return extracted facts only, including file missing/unsupported notes if applicable."
            )
        if self.spec.role == "Web Agent":
            return (
                "Use the provided Tool context as web/search evidence when available. "
                "Do not output tool calls. Return concrete findings and, if possible, the exact candidate answer. "
                "If Tool context is weak or empty, use your own model knowledge and reasoning to produce the best candidate answer; "
                "mark uncertainty briefly, but do not default to unknown unless the task is genuinely impossible."
            )
        if self.spec.role == "Writing Agent":
            return (
                "You are the final GAIA answer agent. Use the original task and previous artifacts. "
                "Return exactly one concise line beginning with 'FINAL ANSWER:'. "
                "If previous artifacts are incomplete, solve from the original task using reasoning and available model knowledge. "
                "Do not output unknown unless the answer is genuinely impossible."
            )
        return ""
