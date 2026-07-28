from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from co_evolution.experiments.appworld import AppWorldAdapter, AppWorldExperimentRunner
from co_evolution.execution.appworld_executor import AppWorldRolloutExecutor, ToolCapability
from co_evolution.llm.client import ToolCall, ToolChatResponse
from co_evolution.schemas import Agent, Plan, PlanStep, Subtask, TaskSpec, Trajectory


class ScriptedLLM:
    def __init__(self, responses: list[str] | None = None) -> None:
        self.messages: list[list[dict[str, str]]] = []
        self.responses = iter(
            responses
            or [
                "{}",
                "{}",
                "Plan: inspect the allowed app and complete the task.",
                "```python\napis.supervisor.complete_task()\n```",
                "The execution trace shows that the task was marked complete.",
            ]
        )

    def chat(self, messages: list[dict[str, str]], *, temperature: float = 0.2, max_tokens: int = 1024) -> str:
        self.messages.append(messages)
        return next(self.responses)


class NativeToolLLM(ScriptedLLM):
    def __init__(self, calls: list[ToolCall]) -> None:
        super().__init__([])
        self.calls = iter(calls)
        self.tools_seen: list[list[dict[str, object]]] = []

    def chat_with_tools(
        self,
        messages: list[dict[str, object]],
        *,
        tools: list[dict[str, object]],
        temperature: float = 0.2,
        max_tokens: int = 1024,
        tool_choice: str = "required",
    ) -> ToolChatResponse:
        self.tools_seen.append(tools)
        return ToolChatResponse("", [next(self.calls)])


class FakeReport:
    def to_dict(self) -> dict[str, object]:
        return {"success": True, "pass_count": 2, "num_tests": 2}


class PartialFakeReport:
    def to_dict(self) -> dict[str, object]:
        return {"success": False, "passes": [{"label": "safety"}], "failures": [{"label": "goal"}], "num_tests": 2}


class FakeTask:
    instruction = "Complete the safe test task."
    allowed_apps = ["supervisor"]


class FakeWorld:
    def __init__(self) -> None:
        self.task = FakeTask()
        self.completed = False
        self.closed = False
        self.executed: list[str] = []

    def execute(self, code: str) -> str:
        self.executed.append(code)
        if "apis.supervisor.complete_task()" in code:
            self.completed = True
            return "Task marked complete."
        return "ok"

    def task_completed(self) -> bool:
        return self.completed

    def evaluate(self) -> FakeReport:
        return FakeReport()

    def close(self) -> None:
        self.closed = True


class DynamicDocsWorld:
    def __init__(self) -> None:
        self.completed = False
        self.executed: list[str] = []

    def execute(self, code: str) -> str:
        self.executed.append(code)
        if "apis.api_docs.search_api_docs" in code:
            return json.dumps(
                [
                    {
                        "app_name": "spotify",
                        "api_name": "list_songs",
                    }
                ]
            )
        if "apis.spotify.list_songs()" in code:
            self.completed = True
            return "Listed songs."
        return "ok"

    def task_completed(self) -> bool:
        return self.completed


class NavigationTask:
    instruction = "List the user's Spotify songs."
    allowed_apps = ["api_docs", "spotify", "supervisor"]


class NavigationWorld:
    task = NavigationTask()

    def __init__(self) -> None:
        self.completed = False
        self.executed: list[str] = []

    def execute(self, code: str) -> str:
        self.executed.append(code)
        if "apis.api_docs.search_api_docs" in code:
            return json.dumps([{"app_name": "spotify", "api_name": "list_songs"}])
        if "apis.spotify.list_songs()" in code:
            self.completed = True
            return "Listed songs."
        return "unexpected call"

    def task_completed(self) -> bool:
        return self.completed


class AnswerWorld:
    task = NavigationTask()

    def __init__(self) -> None:
        self.completed = False
        self.executed: list[str] = []

    def execute(self, code: str) -> str:
        self.executed.append(code)
        if "apis.api_docs.search_api_docs" in code:
            return json.dumps([{"app_name": "spotify", "api_name": "list_songs"}])
        if "apis.spotify.list_songs()" in code:
            return "The only matching song is Rain."
        if "apis.supervisor.complete_task(status='success', answer='Rain')" in code:
            self.completed = True
            return "Task marked complete."
        return "unexpected call"

    def task_completed(self) -> bool:
        return self.completed


class AuthenticationFailureWorld:
    task = NavigationTask()

    def __init__(self) -> None:
        self.executed: list[str] = []

    def execute(self, code: str) -> str:
        self.executed.append(code)
        if "apis.api_docs.search_api_docs" in code:
            return json.dumps(
                [
                    {"app_name": "spotify", "api_name": "list_songs"},
                    {"app_name": "spotify", "api_name": "login"},
                ]
            )
        if "apis.spotify.list_songs()" in code:
            return "401 Invalid credentials"
        if "apis.spotify.login" in code:
            return "Login should not be executed without a credential source."
        return "unexpected call"

    def task_completed(self) -> bool:
        return False


class CredentialChainWorld:
    task = NavigationTask()

    def __init__(self) -> None:
        self.completed = False
        self.executed: list[str] = []

    def execute(self, code: str) -> str:
        self.executed.append(code)
        if "apis.supervisor.show_profile" in code:
            return json.dumps({"email": "agent@example.com"})
        if "apis.supervisor.show_account_passwords" in code:
            return json.dumps([{"account_name": "spotify", "password": "secret-password"}])
        if "apis.spotify.login" in code:
            if "agent@example.com" not in code or "secret-password" not in code:
                return "401 Invalid credentials"
            return json.dumps({"access_token": "secret-token", "token_type": "Bearer"})
        if "apis.spotify.list_songs" in code:
            if "secret-token" not in code:
                return "401 Invalid credentials"
            return json.dumps([{"title": "Rain"}])
        return "unexpected call"

    def task_completed(self) -> bool:
        return self.completed


def navigation_action_contract(selected_api: str = "apis.spotify.list_songs") -> dict[str, object]:
    return {
        "artifact": "documentation",
        "summary": "The song listing API is available.",
        "open_questions": [],
        "documented_apis": [selected_api],
        "phase": "execute",
        "selected_api": selected_api,
        "allowed_api_calls": [selected_api],
        "parameters": {},
        "required_auth": "None",
        "credential_source": "not_required",
        "preconditions": [],
        "expected_output": "A list of songs.",
        "next_action": f"Call {selected_api}().",
        "failure_transition": "replan_api",
    }


def finalization_contract(answer: str) -> dict[str, object]:
    return {
        "phase": "finalize",
        "selected_api": "apis.supervisor.complete_task",
        "allowed_api_calls": ["apis.supervisor.complete_task"],
        "parameters": {},
        "required_auth": "not_required",
        "credential_source": "environment observation",
        "preconditions": ["answer extracted from observation"],
        "expected_output": "Task marked complete.",
        "next_action": "Stop after successful completion.",
        "failure_transition": "stop",
        "completion_mode": "answer",
        "completion_args": {"status": "success", "answer": answer},
    }


class AppWorldRunnerTests(unittest.TestCase):
    def test_native_tool_call_executes_documented_api_without_action_contract(self) -> None:
        agent = Agent("executor", "App Executor", "Execute documented AppWorld actions.")
        llm = NativeToolLLM([ToolCall("call_1", "appworld__spotify__list_songs", {})])
        executor = AppWorldRolloutExecutor([agent], [], llm, max_actions=1)
        world = NavigationWorld()
        trajectory = Trajectory(task_id="native_tool_task")
        capability = ToolCapability(
            "cap_native", agent.id, agent.role, 1,
            frozenset({"apis.spotify.list_songs"}), ("artifact_navigate",),
        )
        documentation = json.dumps(
            [{"app_name": "spotify", "api_name": "list_songs", "description": "List songs.", "parameters": []}]
        )

        output = executor._run_actions(
            world,
            agent,
            None,
            "Task instruction: list songs.",
            trajectory,
            capability,
            None,
            None,
            None,
            {"artifact_navigate": json.dumps({"artifact": documentation, "documented_apis": ["apis.spotify.list_songs"]})},
        )

        self.assertIn("apis.spotify.list_songs", output)
        self.assertEqual(world.executed, ["apis.spotify.list_songs()"])
        self.assertTrue(trajectory.environment_events[0]["native_tool_call"])
        self.assertEqual(llm.tools_seen[0][0]["function"]["name"], "appworld__spotify__list_songs")

    def test_native_tool_call_rejects_undocumented_arguments_before_execution(self) -> None:
        agent = Agent("executor", "App Executor", "Execute documented AppWorld actions.")
        llm = NativeToolLLM([ToolCall("call_1", "appworld__spotify__list_songs", {"invented": "value"})])
        executor = AppWorldRolloutExecutor([agent], [], llm, max_actions=1)
        world = NavigationWorld()
        trajectory = Trajectory(task_id="native_tool_invalid_args")
        capability = ToolCapability("cap_native", agent.id, agent.role, 1, frozenset({"apis.spotify.list_songs"}), ())
        docs = {"navigation": json.dumps({"artifact": json.dumps([{"app_name": "spotify", "api_name": "list_songs", "parameters": []}]), "documented_apis": ["apis.spotify.list_songs"]})}

        executor._run_actions(world, agent, None, "Task instruction.", trajectory, capability, None, None, None, docs)

        self.assertEqual(world.executed, [])
        self.assertFalse(trajectory.environment_events[0]["accepted"])
        self.assertIn("not documented", trajectory.environment_events[0]["output"])

    def test_native_tool_registry_excludes_login(self) -> None:
        executor = AppWorldRolloutExecutor([], [], ScriptedLLM())
        documentation = json.dumps(
            [
                {"app_name": "spotify", "api_name": "login", "parameters": []},
                {"app_name": "spotify", "api_name": "list_songs", "parameters": []},
            ]
        )

        tools, mapping = executor._appworld_native_tools(
            {"navigation": json.dumps({"artifact": documentation})},
            {"apis.spotify.login", "apis.spotify.list_songs"},
        )

        self.assertEqual(set(mapping.values()), {"apis.spotify.list_songs"})
        self.assertEqual([tool["function"]["name"] for tool in tools], ["appworld__spotify__list_songs"])

    def test_executor_without_action_contract_cannot_submit_or_call_environment(self) -> None:
        agent = Agent("executor", "App Executor", "Execute documented AppWorld actions.")
        executor = AppWorldRolloutExecutor([agent], [], ScriptedLLM())
        world = NavigationWorld()
        trajectory = Trajectory(task_id="missing_contract")
        capability = ToolCapability(
            "cap_missing", agent.id, agent.role, 1,
            frozenset({"apis.supervisor.complete_task"}), (),
        )

        output = executor._run_actions(
            world, agent, None, "Task instruction: answer a question.", trajectory,
            capability, None, None, None,
        )

        self.assertIn("no valid ActionContract", output)
        self.assertEqual(world.executed, [])
        self.assertFalse(world.task_completed())

    def test_code_extractor_removes_an_unclosed_python_fence(self) -> None:
        executor = AppWorldRolloutExecutor([], [], ScriptedLLM())

        code = executor._extract_code("```python\napis.supervisor.complete_task()")

        self.assertEqual(code, "apis.supervisor.complete_task()")

    def test_navigation_code_must_expose_documentation_result(self) -> None:
        executor = AppWorldRolloutExecutor([], [], ScriptedLLM())

        self.assertFalse(executor._navigation_code_exposes_result('apis.api_docs.search_api_docs(query="spotify")'))
        self.assertTrue(executor._navigation_code_exposes_result('print(apis.api_docs.search_api_docs(query="spotify"))'))
        self.assertTrue(executor._navigation_code_exposes_result('docs = apis.api_docs.search_api_docs(query="spotify")\nprint(docs)'))

    def test_task_grounded_navigation_fallback_searches_business_capability_not_login(self) -> None:
        executor = AppWorldRolloutExecutor([], [], ScriptedLLM())
        context = "Task instruction:\nFind the most-liked song in my playlists.\n\nAllowed apps: spotify"
        documentation = [json.dumps([{"app_name": "spotify", "api_name": "login"}])]

        code = executor._task_grounded_navigation_query(context, documentation)

        self.assertIn("most-liked song", code)
        self.assertIn("like_count", code)
        self.assertIn("play_count", code)

    def test_bootstrap_retrieves_api_documentation_with_a_fixed_api_call(self) -> None:
        executor = AppWorldRolloutExecutor([], [], ScriptedLLM())
        world = FakeWorld()
        trajectory = Trajectory(task_id="task_1")

        documentation = executor._bootstrap_api_docs(
            world,
            "Find the user\'s Spotify tracks.",
            ["api_docs", "spotify"],
            trajectory,
        )

        self.assertIn("Retrieved API documentation", documentation)
        self.assertEqual(
            world.executed,
            [
                "print(apis.api_docs.search_api_docs(query=\"Find the user\'s Spotify tracks.\", page_limit=12))"
            ],
        )
        self.assertEqual(trajectory.environment_events[0]["step"], "api_docs_bootstrap")

    def test_api_allowlist_rejects_undocumented_calls_and_executor_cannot_use_docs(self) -> None:
        executor = AppWorldRolloutExecutor([], [], ScriptedLLM())
        documented = executor._documented_api_calls(
            '[{"app_name": "spotify", "api_name": "list_songs"}]'
        )

        self.assertIsNone(executor._validate_code("apis.spotify.list_songs()", documented))
        error = executor._validate_code("apis.spotify.make_up_an_api()", documented)
        self.assertIn("undocumented AppWorld API call", error or "")
        self.assertIsNone(
            executor._validate_code(
                'apis.api_docs.search_api_docs(query="spotify login")',
                {executor.API_DOCS_CALL},
            )
        )
        error = executor._validate_code(
            'apis.api_docs.search_api_docs("spotify login")',
            {executor.API_DOCS_CALL},
        )
        self.assertEqual(error, "api_docs.search_api_docs requires keyword argument query=...")

        error = executor._validate_code(
            'apis.spotify.login("user@example.com", "password")',
            {"apis.spotify.login"},
        )
        self.assertEqual(
            error,
            "apis.spotify.login requires keyword arguments; positional arguments are not supported",
        )
        allowed = executor._executor_allowed_api_calls(
            {
                "navigation": json.dumps(
                    {
                        "documented_apis": [
                            "apis.api_docs.show_api_doc",
                            "apis.api_docs.search_api_docs",
                            "apis.spotify.list_songs",
                        ]
                    }
                )
            }
        )
        self.assertEqual(allowed, {"apis.spotify.list_songs", "apis.supervisor.complete_task"})

    def test_documented_api_parser_ignores_nested_parameter_lists_in_truncated_docs(self) -> None:
        executor = AppWorldRolloutExecutor([], [], ScriptedLLM())
        documentation = (
            'Retrieved API documentation:\n'
            '[{"app_name":"spotify","api_name":"list_songs","parameters":['
            '{"name":"access_token"}, {"name":"playlist_id"}]},\n... [truncated] ...\n'
            '{"app_name":"spotify","api_name":"show_playlist"}]'
        )

        calls = executor._documented_api_calls(documentation)

        self.assertEqual(calls, {"apis.spotify.list_songs", "apis.spotify.show_playlist"})

    def test_navigator_queries_docs_and_executor_uses_only_navigator_handoff(self) -> None:
        llm = ScriptedLLM(
            [
                '```python\nprint(apis.api_docs.search_api_docs(query="spotify songs"))\n```',
                '```python\nprint(apis.api_docs.search_api_docs(query="spotify login"))\n```',
                json.dumps(navigation_action_contract()),
                "```python\napis.spotify.list_songs()\n```",
            ]
        )
        executor = AppWorldRolloutExecutor(
            [
                Agent("navigator", "API Navigator", "Find documented APIs."),
                Agent("executor", "App Executor", "Execute documented APIs."),
            ],
            [],
            llm,
            max_actions=3,
        )
        task_spec = TaskSpec(
            "navigation_task",
            "List the user's Spotify songs.",
            [
                Subtask("navigate", "Find the song API.", "API Navigator"),
                Subtask("execute", "List songs.", "App Executor", dependencies=["navigate"]),
            ],
        )
        plan = Plan(
            "navigation_task",
            [
                PlanStep(1, "navigate", "navigator", None, None, "artifact_navigate"),
                PlanStep(
                    2,
                    "execute",
                    "executor",
                    None,
                    "artifact_navigate",
                    "artifact_execute",
                    dependency=["artifact_navigate"],
                ),
            ],
        )

        trajectory = executor.run(NavigationWorld(), task_spec, plan)

        navigation = json.loads(trajectory.artifacts["artifact_navigate"])
        self.assertEqual(navigation["selected_api"], "apis.spotify.list_songs")
        self.assertEqual(
            trajectory.environment_events[0]["code"],
            'print(apis.api_docs.search_api_docs(query="spotify songs"))',
        )
        self.assertEqual(
            trajectory.environment_events[1]["code"],
            'print(apis.api_docs.search_api_docs(query="spotify login"))',
        )
        self.assertEqual(trajectory.environment_events[2]["code"], "apis.spotify.list_songs()")
        self.assertTrue(trajectory.metadata["task_completed"])
        self.assertEqual(trajectory.metadata["documented_api_calls"], ["apis.spotify.list_songs"])
        capability_events = trajectory.metadata["tool_capability_events"]
        issued = [event for event in capability_events if event["event"] == "issued"]
        revoked = [event for event in capability_events if event["event"] == "revoked"]
        self.assertEqual([event["role"] for event in issued], ["API Navigator", "App Executor"])
        self.assertEqual(issued[0]["allowed_api_calls"], ["apis.api_docs.search_api_docs"])
        self.assertEqual(
            issued[1]["allowed_api_calls"],
            ["apis.spotify.list_songs"],
        )
        self.assertEqual([event["capability_id"] for event in revoked], [event["capability_id"] for event in issued])

    def test_navigator_repairs_invalid_action_contract_without_extra_environment_action(self) -> None:
        repaired = navigation_action_contract()
        llm = ScriptedLLM(
            [
                '```python\nprint(apis.api_docs.search_api_docs(query="spotify songs"))\n```',
                '```python\nprint(apis.api_docs.search_api_docs(query="spotify login"))\n```',
                json.dumps({"selected_api": "", "allowed_api_calls": [], "phase": ""}),
                json.dumps(repaired),
                "```python\napis.spotify.list_songs()\n```",
            ]
        )
        executor = AppWorldRolloutExecutor(
            [Agent("navigator", "API Navigator", "Find documented APIs."), Agent("executor", "App Executor", "Execute documented APIs.")],
            [], llm, max_actions=3,
        )
        spec = TaskSpec("repair_contract", "List the user's Spotify songs.", [Subtask("navigate", "Find API.", "API Navigator"), Subtask("execute", "List songs.", "App Executor", dependencies=["navigate"])])
        plan = Plan("repair_contract", [PlanStep(1, "navigate", "navigator", None, None, "artifact_navigate"), PlanStep(2, "execute", "executor", None, "artifact_navigate", "artifact_execute", dependency=["artifact_navigate"])])

        trajectory = executor.run(NavigationWorld(), spec, plan)

        self.assertEqual(json.loads(trajectory.artifacts["artifact_navigate"])["selected_api"], "apis.spotify.list_songs")
        self.assertEqual(len(trajectory.environment_events), 3)
        self.assertEqual(trajectory.environment_events[-1]["code"], "apis.spotify.list_songs()")

    def test_navigator_canonicalizes_a_minimal_documented_api_decision(self) -> None:
        llm = ScriptedLLM(
            [
                json.dumps(
                    {
                        "phase": "execute",
                        "selected_api": "apis.spotify.list_songs",
                        "credential_state": "not_required",
                        "preconditions": [],
                        "rationale": "The documented song endpoint is the next read action.",
                    }
                )
            ]
        )
        executor = AppWorldRolloutExecutor([], [], llm)
        trajectory = Trajectory(task_id="minimal_navigation_contract")

        handoff = executor._navigation_handoff(
            Agent("navigator", "API Navigator", "Find documented APIs."),
            "List Spotify songs.",
            [json.dumps([{"app_name": "spotify", "api_name": "list_songs"}])],
            trajectory,
        )

        payload = json.loads(handoff)
        self.assertEqual(payload["selected_api"], "apis.spotify.list_songs")
        self.assertEqual(payload["allowed_api_calls"], ["apis.spotify.list_songs"])
        self.assertEqual(payload["failure_transition"], "replan_api")
        self.assertEqual(trajectory.metadata["navigation_contract_attempts"][0]["outcome"], "accepted")

    def test_navigator_records_parse_failure_instead_of_hiding_it(self) -> None:
        llm = ScriptedLLM(["I will use the Spotify API.", "Still not JSON."])
        executor = AppWorldRolloutExecutor([], [], llm)
        trajectory = Trajectory(task_id="observable_navigation_failure")

        handoff = executor._navigation_handoff(
            Agent("navigator", "API Navigator", "Find documented APIs."),
            "List Spotify songs.",
            [json.dumps([{"app_name": "spotify", "api_name": "list_songs"}])],
            trajectory,
        )

        payload = json.loads(handoff)
        attempts = trajectory.metadata["navigation_contract_attempts"]
        self.assertEqual(payload["selected_api"], "")
        self.assertEqual([attempt["stage"] for attempt in attempts], ["initial", "repair"])
        self.assertTrue(all(attempt["parse_error"] == "valid_json_object" for attempt in attempts))

    def test_navigator_rejects_model_claimed_credentials_without_context_values(self) -> None:
        llm = ScriptedLLM(
            [
                json.dumps(
                    {
                        "phase": "authenticate",
                        "selected_api": "apis.spotify.login",
                        "credential_state": "task_context",
                        "preconditions": [],
                        "rationale": "Login is documented.",
                    }
                )
            ]
        )
        executor = AppWorldRolloutExecutor([], [], llm)
        docs = json.dumps(
            [
                {
                    "app_name": "spotify",
                    "api_name": "login",
                    "parameters": [
                        {"name": "username", "required": True},
                        {"name": "password", "required": True},
                    ],
                }
            ]
        )

        handoff = executor._navigation_handoff(
            Agent("navigator", "API Navigator", "Find documented APIs."),
            "Log in to Spotify. No account credentials are included.",
            [docs],
        )

        contract = json.loads(handoff)
        self.assertEqual(contract["selected_api"], "")
        self.assertEqual(contract["allowed_api_calls"], [])

    def test_executor_uses_supervisor_credentials_without_persisting_secrets(self) -> None:
        llm = ScriptedLLM(["```python\nprint(apis.spotify.list_songs())\n```"])
        executor_agent = Agent("executor", "App Executor", "Execute documented APIs.")
        executor = AppWorldRolloutExecutor([executor_agent], [], llm, max_actions=4)
        catalog = [
            "apis.supervisor.show_profile",
            "apis.supervisor.show_account_passwords",
            "apis.spotify.login",
            "apis.spotify.list_songs",
        ]
        contract = {
            "phase": "credential_retrieval",
            "selected_api": "apis.supervisor.show_profile",
            "allowed_api_calls": ["apis.supervisor.show_profile"],
            "parameters": {},
            "required_auth": "not_required",
            "credential_source": "not_required",
            "preconditions": [],
            "expected_output": "Profile handle.",
            "next_action": "Read account-password handles.",
            "failure_transition": "replan_api",
            "documented_apis": catalog,
            "credential_target_api": "apis.spotify.list_songs",
        }
        trajectory = Trajectory(task_id="credential_chain")
        capability = ToolCapability(
            "cap_credential", executor_agent.id, executor_agent.role, 1,
            frozenset({"apis.supervisor.show_profile"}), ("artifact_navigate",),
        )

        output = executor._run_actions(
            CredentialChainWorld(), executor_agent, None, "List Spotify songs.", trajectory,
            capability, contract, None, None, {},
        )

        self.assertEqual(len(trajectory.environment_events), 4)
        self.assertIn("apis.spotify.login", trajectory.environment_events[2]["code"])
        self.assertIn("access_token", trajectory.environment_events[3]["code"])
        serialized = json.dumps({"events": trajectory.environment_events, "output": output})
        self.assertNotIn("secret-password", serialized)
        self.assertNotIn("secret-token", serialized)
        self.assertNotIn("agent@example.com", serialized)
        self.assertEqual(
            trajectory.metadata["credential_handles"],
            {"profile_email": True, "password_apps": ["spotify"], "access_token_apps": ["spotify"]},
        )

    def test_navigator_starts_credential_chain_for_a_protected_business_api(self) -> None:
        llm = ScriptedLLM(
            [
                json.dumps(
                    {
                        "phase": "execute",
                        "selected_api": "apis.spotify.list_songs",
                        "credential_state": "unavailable",
                        "preconditions": [],
                        "rationale": "List the requested songs.",
                    }
                )
            ]
        )
        executor = AppWorldRolloutExecutor([], [], llm)
        docs = json.dumps(
            [
                {"app_name": "spotify", "api_name": "list_songs", "parameters": [{"name": "access_token", "required": True}]},
                {"app_name": "spotify", "api_name": "login", "parameters": [{"name": "username", "required": True}, {"name": "password", "required": True}]},
                {"app_name": "supervisor", "api_name": "show_profile", "parameters": []},
                {"app_name": "supervisor", "api_name": "show_account_passwords", "parameters": []},
            ]
        )

        handoff = executor._navigation_handoff(
            Agent("navigator", "API Navigator", "Find documented APIs."),
            "List Spotify songs.",
            [docs],
        )

        contract = json.loads(handoff)
        self.assertEqual(contract["phase"], "credential_retrieval")
        self.assertEqual(contract["selected_api"], "apis.supervisor.show_profile")
        self.assertEqual(contract["credential_target_api"], "apis.spotify.list_songs")

    def test_navigator_normalizes_model_api_names_without_relaxing_catalog_guard(self) -> None:
        llm = ScriptedLLM(
            [
                json.dumps(
                    {
                        "phase": "execute",
                        "selected_api": "spotify.list_songs",
                        "allowed_api_calls": ["spotify.list_songs"],
                        "credential_state": "not_required",
                        "preconditions": [],
                        "rationale": "Use the documented read endpoint.",
                    }
                )
            ]
        )
        executor = AppWorldRolloutExecutor([], [], llm)
        handoff = executor._navigation_handoff(
            Agent("navigator", "API Navigator", "Find documented APIs."),
            "List Spotify songs.",
            [json.dumps([{"app_name": "spotify", "api_name": "list_songs"}])],
        )
        contract = json.loads(handoff)
        self.assertEqual(contract["selected_api"], "apis.spotify.list_songs")
        self.assertEqual(contract["allowed_api_calls"], ["apis.spotify.list_songs"])

    def test_handoff_parser_accepts_structured_mapping(self) -> None:
        executor = AppWorldRolloutExecutor([], [], ScriptedLLM([]))
        payload = {"phase": "execute", "selected_api": "apis.spotify.list_songs"}
        self.assertEqual(executor._parse_handoff_json(payload), payload)

    def test_navigator_cannot_start_a_credential_chain_from_supervisor_only(self) -> None:
        llm = ScriptedLLM(
            [
                json.dumps(
                    {
                        "phase": "credential_retrieval",
                        "selected_api": "apis.supervisor.show_account_passwords",
                        "credential_state": "not_required",
                        "preconditions": [],
                        "rationale": "Read account passwords.",
                    }
                )
            ]
        )
        executor = AppWorldRolloutExecutor([], [], llm)
        docs = json.dumps(
            [
                {"app_name": "supervisor", "api_name": "show_account_passwords", "parameters": []},
                {"app_name": "spotify", "api_name": "list_songs", "parameters": [{"name": "access_token", "required": True}]},
                {"app_name": "spotify", "api_name": "login", "parameters": []},
            ]
        )

        handoff = executor._navigation_handoff(
            Agent("navigator", "API Navigator", "Find documented APIs."),
            "List Spotify songs.",
            [docs],
        )

        contract = json.loads(handoff)
        self.assertEqual(contract["selected_api"], "")
        self.assertEqual(contract["allowed_api_calls"], [])

    def test_navigation_and_execution_share_one_environment_action_budget(self) -> None:
        llm = ScriptedLLM(
            [
                '```python\nprint(apis.api_docs.search_api_docs(query="spotify songs"))\n```',
                '```python\nprint(apis.api_docs.search_api_docs(query="spotify login"))\n```',
                json.dumps(navigation_action_contract()),
                "```python\napis.spotify.list_songs()\n```",
                "this response must remain unused",
            ]
        )
        executor = AppWorldRolloutExecutor(
            [
                Agent("navigator", "API Navigator", "Find documented APIs."),
                Agent("executor", "App Executor", "Execute documented APIs."),
            ],
            [],
            llm,
            max_actions=3,
        )
        task_spec = TaskSpec(
            "navigation_budget_task",
            "List the user's Spotify songs.",
            [
                Subtask("navigate", "Find the song API.", "API Navigator"),
                Subtask("execute", "List songs.", "App Executor", dependencies=["navigate"]),
            ],
        )
        plan = Plan(
            "navigation_budget_task",
            [
                PlanStep(1, "navigate", "navigator", None, None, "artifact_navigate"),
                PlanStep(
                    2,
                    "execute",
                    "executor",
                    None,
                    "artifact_navigate",
                    "artifact_execute",
                    dependency=["artifact_navigate"],
                ),
            ],
        )
        world = NavigationWorld()

        trajectory = executor.run(world, task_spec, plan)

        self.assertEqual(len(world.executed), 3)
        self.assertTrue(all(event["executed"] for event in trajectory.environment_events))
        self.assertEqual(
            trajectory.metadata["environment_action_budget"],
            {"limit": 3, "used": 3, "remaining": 0},
        )
        self.assertNotIn("Maximum number of executions", "\n".join(world.executed))
        self.assertEqual(next(llm.responses), "this response must remain unused")

    def test_runtime_verifier_finalizes_question_with_nonempty_answer_contract(self) -> None:
        llm = ScriptedLLM(
            [
                '```python\nprint(apis.api_docs.search_api_docs(query="spotify songs"))\n```',
                '```python\nprint(apis.api_docs.search_api_docs(query="spotify login"))\n```',
                json.dumps(navigation_action_contract()),
                "```python\napis.spotify.list_songs()\n```",
                json.dumps(
                    {
                        "decision": "finalize",
                        "reason": "The exact answer appears in the observation.",
                        "completion": {"mode": "answer", "answer": "Rain"},
                    }
                ),
            ]
        )
        executor = AppWorldRolloutExecutor(
            [
                Agent("navigator", "API Navigator", "Find documented APIs."),
                Agent("executor", "App Executor", "Execute documented APIs."),
                Agent("verifier", "State Verifier", "Verify evidence and choose the next state."),
            ],
            [],
            llm,
            max_actions=4,
        )
        task_spec = TaskSpec(
            "answer_contract_task",
            "List the user's Spotify songs.",
            [
                Subtask("navigate", "Find the song API.", "API Navigator"),
                Subtask("execute", "List songs.", "App Executor", dependencies=["navigate"]),
            ],
        )
        plan = Plan(
            "answer_contract_task",
            [
                PlanStep(1, "navigate", "navigator", None, None, "artifact_navigate"),
                PlanStep(2, "execute", "executor", None, "artifact_navigate", "artifact_execute", dependency=["artifact_navigate"]),
            ],
        )
        world = AnswerWorld()

        trajectory = executor.run(world, task_spec, plan)

        self.assertTrue(world.completed)
        self.assertIn("apis.supervisor.complete_task(status='success', answer='Rain')", world.executed)
        self.assertNotIn("apis.supervisor.complete_task()", world.executed)
        self.assertEqual(trajectory.metadata["runtime_action_states"][0]["decision"], "finalize")
        self.assertEqual(trajectory.metadata["runtime_action_states"][0]["decision_source"], "runtime_task_controller")
        self.assertEqual(trajectory.metadata["runtime_action_states"][0]["observation_source_agent"], "executor")
        self.assertTrue(any(message["role"] == "runtime_task_controller" for message in trajectory.messages))

    def test_authentication_failure_reopens_navigation_and_blocks_fabricated_credentials(self) -> None:
        initial_contract = navigation_action_contract()
        initial_contract["documented_apis"] = ["apis.spotify.list_songs", "apis.spotify.login"]
        recovery_contract = navigation_action_contract("apis.spotify.login")
        recovery_contract.update(
            {
                "phase": "authenticate",
                "required_auth": "Spotify credentials are required.",
                "credential_source": "unavailable in task context",
                "preconditions": ["credentials supplied by task context"],
                "failure_transition": "stop",
            }
        )
        llm = ScriptedLLM(
            [
                '```python\nprint(apis.api_docs.search_api_docs(query="spotify songs"))\n```',
                '```python\nprint(apis.api_docs.search_api_docs(query="spotify login"))\n```',
                json.dumps(initial_contract),
                "```python\napis.spotify.list_songs()\n```",
                '```python\nprint(apis.api_docs.search_api_docs(query="spotify authentication"))\n```',
                json.dumps(recovery_contract),
            ]
        )
        executor = AppWorldRolloutExecutor(
            [
                Agent("navigator", "API Navigator", "Find documented APIs."),
                Agent("executor", "App Executor", "Execute documented APIs."),
            ],
            [],
            llm,
            max_actions=5,
        )
        task_spec = TaskSpec(
            "auth_recovery_task",
            "List the user's Spotify songs.",
            [
                Subtask("navigate", "Find the song API.", "API Navigator"),
                Subtask("execute", "List songs.", "App Executor", dependencies=["navigate"]),
            ],
        )
        plan = Plan(
            "auth_recovery_task",
            [
                PlanStep(1, "navigate", "navigator", None, None, "artifact_navigate"),
                PlanStep(2, "execute", "executor", None, "artifact_navigate", "artifact_execute", dependency=["artifact_navigate"]),
            ],
        )
        world = AuthenticationFailureWorld()

        trajectory = executor.run(world, task_spec, plan)

        self.assertEqual(sum("apis.api_docs.search_api_docs" in code for code in world.executed), 3)
        self.assertTrue(any("401 Invalid credentials" in event["output"] for event in trajectory.environment_events))
        self.assertFalse(any("apis.spotify.login" in code for code in world.executed))
        self.assertTrue(trajectory.metadata["runtime_navigation_recoveries"][0]["accepted"])

    def test_empty_answer_finalization_contract_is_rejected(self) -> None:
        executor = AppWorldRolloutExecutor([], [], ScriptedLLM())

        self.assertIsNone(executor._normalize_action_contract(finalization_contract("")))

    def test_rollout_repairs_truncated_code_before_environment_execution(self) -> None:
        worlds: list[FakeWorld] = []

        def factory(**_: object) -> FakeWorld:
            world = FakeWorld()
            worlds.append(world)
            return world

        llm = ScriptedLLM(
            [
                "{}",
                "{}",
                "Plan: complete the safe task.",
                "```python\nif True:\n    apis.supervisor.complete_task(",
                "```python\napis.supervisor.complete_task()\n```",
                "The repaired action completed the task.",
            ]
        )
        with tempfile.TemporaryDirectory() as directory:
            runner = AppWorldExperimentRunner(
                bank_dir=Path(directory) / "banks",
                output_dir=Path(directory) / "runs",
                llm_client=llm,
                adapter=AppWorldAdapter(world_factory=factory, task_loader=lambda _: ["task_1"]),
                max_actions=1,
            )
            pipeline = runner.build_pipeline()
            result = runner._run_one(
                pipeline,
                "task_1",
                update=False,
                use_team_templates=False,
                run_label="repair",
            )

        self.assertEqual(result["trajectory"].environment_events, [])
        self.assertFalse(worlds[0].completed)
        self.assertIn("no valid ActionContract", result["trajectory"].artifacts["artifact_execute"])

    def test_rollout_uses_executor_and_records_official_style_evaluation(self) -> None:
        worlds: list[FakeWorld] = []

        def factory(**_: object) -> FakeWorld:
            world = FakeWorld()
            worlds.append(world)
            return world

        llm = ScriptedLLM()
        with tempfile.TemporaryDirectory() as directory:
            runner = AppWorldExperimentRunner(
                bank_dir=Path(directory) / "banks",
                output_dir=Path(directory) / "runs",
                llm_client=llm,
                adapter=AppWorldAdapter(world_factory=factory, task_loader=lambda _: ["task_1"]),
                max_actions=2,
            )
            pipeline = runner.build_pipeline()
            result = runner._run_one(
                pipeline,
                "task_1",
                update=False,
                use_team_templates=False,
                run_label="smoke",
            )

        trajectory = result["trajectory"]
        evaluation = result["evaluation"]
        self.assertFalse(worlds[0].completed)
        self.assertTrue(worlds[0].closed)
        self.assertEqual(worlds[0].executed, [])
        self.assertEqual(evaluation.task_score, 1.0)
        self.assertEqual(evaluation.feedback_source, "appworld_state_evaluator")
        self.assertFalse(trajectory.metadata["task_completed"])
        self.assertEqual(len(trajectory.environment_events), 0)
        self.assertNotIn("ground_truth", "\n".join(message[0]["content"] for message in llm.messages))

    def test_adapter_scores_real_report_passes_list(self) -> None:
        world = FakeWorld()
        world.evaluate = lambda: PartialFakeReport()  # type: ignore[method-assign]

        evaluation = AppWorldAdapter().evaluate(world, Trajectory("partial_task"))

        self.assertEqual(evaluation.task_score, 0.5)
        self.assertEqual(evaluation.metadata["passed_test_count"], 1)


if __name__ == "__main__":
    unittest.main()
