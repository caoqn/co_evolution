from __future__ import annotations

import json
import re
from uuid import uuid4

from co_evolution.llm.client import LLMClient, chat_for_json
from co_evolution.schemas import Subtask, TaskSpec


class TaskDecomposer:
    """LLM-first task decomposition with a deterministic offline fallback."""

    ROLE_RULES = [
        ("code", "Coding Agent", ["code_generation", "debugging"]),
        ("代码", "Coding Agent", ["code_generation", "debugging"]),
        ("debug", "Coding Agent", ["code_generation", "debugging"]),
        ("test", "Verification Agent", ["verification", "test_execution"]),
        ("检查", "Verification Agent", ["verification", "test_execution"]),
        ("验证", "Verification Agent", ["verification", "test_execution"]),
        ("论文", "Reading Agent", ["semantic_parsing", "evidence_extraction"]),
        ("阅读", "Reading Agent", ["semantic_parsing", "evidence_extraction"]),
        ("表格", "Data Agent", ["table_analysis", "trend_comparison"]),
        ("分析", "Data Agent", ["table_analysis", "trend_comparison"]),
        ("写", "Writing Agent", ["report_writing", "summarization"]),
        ("报告", "Writing Agent", ["report_writing", "summarization"]),
        ("评价", "Writing Agent", ["report_writing", "summarization"]),
    ]

    def __init__(self, llm_client: LLMClient | None = None) -> None:
        self.llm_client = llm_client
        self.available_roles: list[str] = []

    def set_available_roles(self, roles: list[str]) -> None:
        self.available_roles = sorted(set(roles))

    def decompose(self, raw_task: str) -> TaskSpec:
        if self.llm_client:
            task_spec = self._decompose_with_llm(raw_task)
            if task_spec:
                return task_spec
        return self._fallback_decompose(raw_task)

    def _decompose_with_llm(self, raw_task: str) -> TaskSpec | None:
        prompt = {
            "task": raw_task,
            "available_roles": self.available_roles,
            "instruction": (
                "Decompose the task into the smallest useful independent subtasks. "
                "Return JSON only: {subtasks:[{id,description,required_role,required_functions,dependencies}]}. "
                "Dependencies must contain only earlier/later subtask ids and form a DAG. "
                "Use an available role exactly when roles are provided. Keep independent work parallel by giving it no dependency."
            ),
        }
        try:
            response = chat_for_json(
                self.llm_client,
                [
                    {"role": "system", "content": "You are a precise multi-agent task architect."},
                    {"role": "user", "content": json.dumps(prompt, ensure_ascii=False)},
                ],
                temperature=0.1,
                max_tokens=1200,
            )
            payload = self._extract_json(response)
            return self._task_spec_from_payload(raw_task, payload)
        except Exception:
            return None

    def _task_spec_from_payload(self, raw_task: str, payload: object) -> TaskSpec | None:
        if not isinstance(payload, dict) or not isinstance(payload.get("subtasks"), list):
            return None
        raw_subtasks = payload["subtasks"]
        subtasks: list[Subtask] = []
        seen_ids: set[str] = set()
        for index, item in enumerate(raw_subtasks, start=1):
            if not isinstance(item, dict):
                return None
            subtask_id = str(item.get("id") or f"s{index}").strip()
            description = str(item.get("description") or "").strip()
            role = str(item.get("required_role") or "").strip()
            functions = self._string_list(item.get("required_functions"))
            dependencies = self._string_list(item.get("dependencies"))
            if not subtask_id or not description or not role or subtask_id in seen_ids:
                return None
            if self.available_roles and role not in self.available_roles:
                return None
            seen_ids.add(subtask_id)
            subtasks.append(
                Subtask(
                    id=subtask_id,
                    description=description,
                    required_role=role,
                    required_functions=functions or ["general_reasoning"],
                    dependencies=dependencies,
                )
            )
        if not subtasks or not self._is_valid_dag(subtasks):
            return None
        return TaskSpec(
            task_id=f"task_{uuid4().hex[:8]}",
            raw_task=raw_task,
            subtasks=subtasks,
            required_roles=sorted({item.required_role for item in subtasks}),
            required_functions=sorted({fn for item in subtasks for fn in item.required_functions}),
            metadata={"decomposition_source": "llm"},
        )

    def _fallback_decompose(self, raw_task: str) -> TaskSpec:
        fragments = [item.strip() for item in re.split(r"[。；;\n]", raw_task) if item.strip()]
        if not fragments:
            fragments = [raw_task.strip()]
        subtasks: list[Subtask] = []
        for index, fragment in enumerate(fragments, start=1):
            role, functions = self._infer_role(fragment)
            subtasks.append(
                Subtask(
                    id=f"s{index}",
                    description=fragment,
                    required_role=role,
                    required_functions=functions,
                )
            )
        return TaskSpec(
            task_id=f"task_{uuid4().hex[:8]}",
            raw_task=raw_task,
            subtasks=subtasks,
            required_roles=sorted({item.required_role for item in subtasks}),
            required_functions=sorted({fn for item in subtasks for fn in item.required_functions}),
            metadata={"decomposition_source": "rule_fallback"},
        )

    def _is_valid_dag(self, subtasks: list[Subtask]) -> bool:
        ids = {subtask.id for subtask in subtasks}
        dependencies = {subtask.id: set(subtask.dependencies) for subtask in subtasks}
        if any(not values <= ids or task_id in values for task_id, values in dependencies.items()):
            return False
        completed: set[str] = set()
        while len(completed) < len(ids):
            ready = [task_id for task_id, values in dependencies.items() if task_id not in completed and values <= completed]
            if not ready:
                return False
            completed.update(ready)
        return True

    def _extract_json(self, response: str) -> object:
        start, end = response.find("{"), response.rfind("}")
        if start < 0 or end <= start:
            return None
        return json.loads(response[start : end + 1])

    def _string_list(self, value: object) -> list[str]:
        if not isinstance(value, list):
            return []
        return [str(item).strip() for item in value if str(item).strip()]

    def _infer_role(self, text: str) -> tuple[str, list[str]]:
        lower = text.lower()
        for keyword, role, functions in self.ROLE_RULES:
            if keyword in lower or keyword in text:
                return role, functions
        return "Coordinator Agent", ["general_reasoning"]
