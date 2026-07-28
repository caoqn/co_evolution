from __future__ import annotations

import json

from co_evolution.experiments.appworld import AppWorldTaskDecomposer


class JsonLLM:
    def __init__(self, payload: dict) -> None:
        self.payload = payload

    def chat(self, messages, *, temperature=0.1, max_tokens=1200) -> str:
        return json.dumps(self.payload)


RAW_TASK = """Task ID: app_001
AppWorld instruction:
Find John's phone number and add it to Alice's contact record.
Allowed apps: contacts, api_docs
"""


def test_appworld_uses_task_specific_llm_dag() -> None:
    payload = {
        "subtasks": [
            {"id": "understand", "description": "Identify the target contact update and constraints.", "required_role": "Task Planner", "required_functions": ["appworld_planning", "contact_update"], "dependencies": []},
            {"id": "find_john", "description": "Look up John's verified phone number.", "required_role": "API Navigator", "required_functions": ["contact_lookup", "phone_lookup"], "dependencies": ["understand"]},
            {"id": "find_alice", "description": "Find Alice's existing contact record.", "required_role": "API Navigator", "required_functions": ["contact_lookup"], "dependencies": ["understand"]},
            {"id": "update_contact", "description": "Update Alice's contact record using the verified number.", "required_role": "App Executor", "required_functions": ["appworld_api_execution", "contact_update"], "dependencies": ["understand", "find_john", "find_alice"]},
            {"id": "verify", "description": "Verify Alice's record contains John's number.", "required_role": "State Verifier", "required_functions": ["appworld_state_verification"], "dependencies": ["update_contact"]},
        ]
    }
    decomposer = AppWorldTaskDecomposer(JsonLLM(payload))
    decomposer.set_available_roles(["Task Planner", "API Navigator", "App Executor", "State Verifier"])

    task_spec = decomposer.decompose(RAW_TASK)

    assert task_spec.task_id == "app_001"
    assert task_spec.metadata["decomposition_source"] == "appworld_llm"
    assert [item.id for item in task_spec.subtasks] == ["understand", "find_john", "find_alice", "update_contact", "verify"]
    assert task_spec.subtasks[3].dependencies == ["understand", "find_john", "find_alice"]
    assert task_spec.subtasks[1].required_functions == ["appworld_api_navigation"]
    assert task_spec.metadata["llm_required_functions"]["find_john"] == ["contact_lookup", "phone_lookup"]
    assert task_spec.metadata["required_function_source"] == "appworld_role_contract"


def test_unsafe_appworld_llm_dag_falls_back_to_safe_template() -> None:
    payload = {
        "subtasks": [
            {"id": "do_one", "description": "Mutate state.", "required_role": "App Executor", "required_functions": ["appworld_api_execution"], "dependencies": []},
            {"id": "do_two", "description": "Mutate state again.", "required_role": "App Executor", "required_functions": ["appworld_api_execution"], "dependencies": ["do_one"]},
        ]
    }
    decomposer = AppWorldTaskDecomposer(JsonLLM(payload))
    decomposer.set_available_roles(["Task Planner", "API Navigator", "App Executor", "State Verifier"])

    task_spec = decomposer.decompose(RAW_TASK)

    assert task_spec.metadata["decomposition_source"] == "appworld_safe_template"
    assert [item.id for item in task_spec.subtasks] == ["plan", "navigate", "execute", "verify"]
