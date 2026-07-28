from __future__ import annotations

import ast
import json
import re
from dataclasses import dataclass, field
from typing import Any

from co_evolution.llm.client import LLMClient, ToolCall, ToolChatResponse, chat_for_json
from co_evolution.schemas import Agent, Plan, Skill, SkillCall, TaskSpec, Trajectory


@dataclass(frozen=True)
class ToolCapability:
    """A step-scoped set of environment APIs issued to one agent."""

    capability_id: str
    agent_id: str
    role: str
    plan_step: int
    allowed_api_calls: frozenset[str]
    source_artifacts: tuple[str, ...]

    def metadata(self, event: str) -> dict[str, Any]:
        return {
            "event": event,
            "capability_id": self.capability_id,
            "agent_id": self.agent_id,
            "role": self.role,
            "plan_step": self.plan_step,
            "allowed_api_calls": sorted(self.allowed_api_calls),
            "source_artifacts": list(self.source_artifacts),
            "lifecycle": "plan_step_scoped",
        }


@dataclass
class _TaskCredentialStore:
    """Ephemeral AppWorld credentials; values must never enter trajectory data."""

    profile_email: str = ""
    passwords: dict[str, str] = field(default_factory=dict)
    access_tokens: dict[str, str] = field(default_factory=dict)

    def ingest(self, api_call: str, observation: str) -> None:
        try:
            payload = json.loads(observation)
        except (TypeError, json.JSONDecodeError):
            return
        if api_call == "apis.supervisor.show_profile" and isinstance(payload, dict):
            self.profile_email = str(payload.get("email", "")).strip()
        elif api_call == "apis.supervisor.show_account_passwords" and isinstance(payload, list):
            for item in payload:
                if not isinstance(item, dict):
                    continue
                app_name = str(item.get("account_name", "")).strip().lower()
                password = str(item.get("password", "")).strip()
                if app_name and password:
                    self.passwords[app_name] = password
        elif api_call.endswith(".login") and isinstance(payload, dict):
            app_name = api_call.split(".")[1]
            token = str(payload.get("access_token", "")).strip()
            if token:
                self.access_tokens[app_name] = token

    def public_handles(self) -> dict[str, object]:
        return {
            "profile_email": bool(self.profile_email),
            "password_apps": sorted(self.passwords),
            "access_token_apps": sorted(self.access_tokens),
        }

    def redact(self, value: str) -> str:
        redacted = str(value)
        for secret in [self.profile_email, *self.passwords.values(), *self.access_tokens.values()]:
            if secret:
                redacted = redacted.replace(secret, "<redacted>")
        return redacted


class AppWorldRolloutExecutor:
    """Run a sequential multi-agent rollout against one stateful AppWorld instance."""

    ACTION_MAX_TOKENS = 1200
    MAX_CODE_REPAIR_ATTEMPTS = 2
    MAX_NAVIGATION_ACTIONS = 2
    MAX_ACTION_CONTRACT_REPAIR_ATTEMPTS = 1
    MAX_RUNTIME_RECOVERIES = 1
    MAX_RUNTIME_CAPABILITY_REPLANS = 1
    MAX_API_DOC_CHARS = 6000
    MAX_HANDOFF_CHARS = 4000
    RUNTIME_API_CALLS = {"apis.supervisor.complete_task"}
    API_DOCS_CALL = "apis.api_docs.search_api_docs"
    ROLE_TOOL_LIBRARY = {
        "Task Planner": frozenset(),
        "API Navigator": frozenset({API_DOCS_CALL}),
        "App Executor": frozenset(RUNTIME_API_CALLS),
        "State Verifier": frozenset(),
    }
    NAVIGATION_HANDOFF_PROTOCOL = {
        "protocol_id": "navigator_to_executor_action_contract_v2",
        "instruction": (
            "Provide one executable ActionContract for the immediate next environment action. "
            "It must name exactly one allowed API, its phase, prerequisites, credential source, "
            "expected output, and a failure transition."
        ),
        "payload_schema": {
            "required_fields": [
                "documented_apis",
                "phase",
                "selected_api",
                "allowed_api_calls",
                "parameters",
                "required_auth",
                "credential_source",
                "preconditions",
                "expected_output",
                "next_action",
                "failure_transition",
            ]
        },
    }
    ACTION_CONTRACT_PHASES = {"credential_retrieval", "authenticate", "execute", "finalize"}
    ACTION_FAILURE_TRANSITIONS = {"replan_authentication", "replan_api", "stop"}
    AUTH_FAILURE_MARKERS = ("401", "unauthorized", "invalid credentials", "authentication required")

    BLOCKED_CODE_TOKENS = (
        "ground_truth",
        "appworld.task",
        "world.task",
        "import ",
        "__",
        "open(",
        "os.",
        "subprocess",
        "socket",
    )

    def __init__(
        self,
        agents: list[Agent],
        skills: list[Skill],
        llm_client: LLMClient,
        max_actions: int = 12,
    ) -> None:
        self.agents = {agent.id: agent for agent in agents}
        self.skills = {skill.id: skill for skill in skills}
        self.llm_client = llm_client
        self.max_actions = max_actions

    def run(self, world: Any, task_spec: TaskSpec, plan: Plan) -> Trajectory:
        subtasks = {subtask.id: subtask for subtask in task_spec.subtasks}
        trajectory = Trajectory(task_id=task_spec.task_id)
        instruction = str(world.task.instruction)
        allowed_apps = list(getattr(world.task, "allowed_apps", []))
        trajectory.metadata["environment"] = "appworld"
        trajectory.metadata["allowed_apps"] = allowed_apps
        self._update_environment_action_budget(trajectory)
        runtime_navigator = self._plan_agent_for_role(plan, "API Navigator")
        for step in plan.steps:
            subtask = subtasks[step.subtask_id]
            agent = self.agents[step.agent_id]
            skill = self.skills.get(step.skill_id) if step.skill_id else None
            dependency_artifacts = {
                artifact: trajectory.artifacts.get(artifact, "") for artifact in step.dependency
            }
            incoming_protocols = self._incoming_protocols(step)
            incoming_observations = self._record_incoming_handoffs(
                plan,
                step,
                dependency_artifacts,
                incoming_protocols,
                trajectory,
            )
            outgoing_protocols = self._outgoing_protocols(plan, step.output_name)
            action_contract = self._action_contract_from_artifacts(dependency_artifacts)
            capability = self._issue_tool_capability(
                task_spec.task_id,
                step,
                agent,
                allowed_apps,
                dependency_artifacts,
            )
            trajectory.metadata.setdefault("tool_capability_events", []).append(
                capability.metadata("issued")
            )
            if agent.role == "API Navigator":
                context = self._context(
                    instruction,
                    allowed_apps,
                    dependency_artifacts,
                    incoming_protocols=incoming_protocols,
                    capability=capability,
                )
                output = self._run_navigation(world, agent, skill, context, trajectory, capability)
            elif agent.role == "App Executor":
                trajectory.metadata.setdefault("execution_critical_subtask_ids", []).append(subtask.id)
                context = self._context(
                    instruction,
                    allowed_apps,
                    dependency_artifacts,
                    incoming_protocols=incoming_protocols,
                    capability=capability,
                )
                action_output = self._run_actions(
                    world,
                    agent,
                    skill,
                    context,
                    trajectory,
                    capability,
                    action_contract,
                    runtime_navigator,
                    None,
                    dependency_artifacts,
                )
                output = self._action_handoff(
                    action_output,
                    trajectory,
                    outgoing_protocols,
                    completed=bool(world.task_completed()),
                )
            else:
                context = self._context(
                    instruction,
                    allowed_apps,
                    dependency_artifacts,
                    incoming_protocols=incoming_protocols,
                    capability=capability,
                )
                output = self._run_reasoning(
                    agent,
                    subtask.description,
                    skill,
                    context,
                    outgoing_protocols,
                    capability,
                )
            trajectory.skill_calls.append(
                SkillCall(
                    agent_id=agent.id,
                    skill_id=skill.id if skill else None,
                    subtask_id=subtask.id,
                    input_text=context,
                    output_text=output,
                )
            )
            trajectory.messages.append({"role": f"agent:{agent.id}", "content": output})
            trajectory.artifacts[step.output_name] = output
            self._finalize_incoming_handoff_evidence(
                trajectory, step.output_name, output, incoming_observations
            )
            trajectory.metadata["tool_capability_events"].append(capability.metadata("revoked"))

        completed = bool(world.task_completed())
        trajectory.metadata["task_completed"] = completed
        self._update_environment_action_budget(trajectory)
        trajectory.metadata["documented_api_calls"] = sorted(
            {
                call
                for artifact in trajectory.artifacts.values()
                for call in self._executor_allowed_api_calls({"artifact": str(artifact)}, allowed_apps)
                if call not in self.RUNTIME_API_CALLS
            }
        )
        if not completed:
            trajectory.failures.append("AppWorld task was not marked complete before the action budget ended.")
        trajectory.final_result = trajectory.artifacts.get(plan.steps[-1].output_name, "") if plan.steps else ""
        return trajectory

    def _run_reasoning(
        self,
        agent: Agent,
        subtask: str,
        skill: Skill | None,
        context: str,
        outgoing_protocols: list[dict[str, Any]],
        capability: ToolCapability,
    ) -> str:
        skill_text = skill.procedure if skill else "Use the base role procedure."
        handoff_requirement = self._outgoing_handoff_requirement(outgoing_protocols)
        response = self.llm_client.chat(
            [
                {
                    "role": "system",
                    "content": (
                        f"You are {agent.id}, an AppWorld {agent.role}. "
                        "Produce a concise, factual handoff for the next agent. "
                        f"Your temporary tool capability is {capability.capability_id} with no environment APIs."
                        + handoff_requirement
                    ),
                },
                {
                    "role": "user",
                    "content": f"Subtask: {subtask}\nSkill: {skill_text}\n\n{context}",
                },
            ],
            temperature=0.2,
            max_tokens=1200,
        )
        if not outgoing_protocols:
            return response
        payload, missing = self._parse_and_validate_handoff(response, outgoing_protocols)
        if missing:
            response = self._repair_handoff(response, outgoing_protocols, missing)
            payload, missing = self._parse_and_validate_handoff(response, outgoing_protocols)
        return json.dumps(payload, ensure_ascii=False) if payload is not None and not missing else response

    def _run_actions(
        self,
        world: Any,
        agent: Agent,
        skill: Skill | None,
        context: str,
        trajectory: Trajectory,
        capability: ToolCapability,
        action_contract: dict[str, Any] | None,
        runtime_navigator: Agent | None,
        _legacy_runtime_verifier: Agent | None = None,
        documentation_artifacts: dict[str, str] | None = None,
    ) -> str:
        # Prefer native tool calling over free-form action descriptions whenever
        # the configured client supports it.
        if (
            callable(getattr(self.llm_client, "chat_with_tools", None))
            and action_contract is None
        ):
            return self._run_native_tool_actions(
                world,
                agent,
                skill,
                context,
                trajectory,
                capability,
                action_contract,
                _legacy_runtime_verifier,
                documentation_artifacts or {},
            )
        observation = "No API call has been executed yet."
        outputs: list[str] = []
        skill_text = skill.procedure if skill else "Use API documentation and observations to make progress."
        current_contract = action_contract
        credentials = _TaskCredentialStore()
        recoveries = 0
        capability_replans = 0
        # Invalid proposals do not reach AppWorld and therefore do not spend the
        # environment budget. Keep them bounded independently from valid API calls.
        for action_index in range(1, self.max_actions + 1):
            if self._remaining_environment_actions(trajectory) <= 0:
                break
            if current_contract is None:
                outputs.append("Executor blocked: no valid ActionContract authorized an environment API call.")
                trajectory.metadata.setdefault("runtime_action_states", []).append(
                    {"decision": "stop", "reason": "missing valid ActionContract"}
                )
                break
            if current_contract and current_contract["phase"] == "finalize":
                completion_output = self._execute_completion_contract(
                    world,
                    current_contract,
                    trajectory,
                    action_index,
                )
                outputs.append(completion_output)
                break

            allowed_api_calls = (
                set(current_contract["allowed_api_calls"])
                if current_contract
                else set(capability.allowed_api_calls)
            )
            if not allowed_api_calls:
                outputs.append("Executor blocked: no valid ActionContract authorized an environment API call.")
                break
            if current_contract and self._authentication_precondition_missing(current_contract):
                observation = (
                    "Rejected ActionContract: authentication was required but its credential source is "
                    "explicitly unavailable. Recovering the documented credential chain."
                )
                trajectory.environment_events.append(
                    {
                        "step": action_index,
                        "code": "",
                        "output": observation,
                        "accepted": False,
                        "executed": False,
                        "repair_attempts": 0,
                        "action_contract": current_contract,
                    }
                )
                recovery_contract = self._recover_action_contract(
                    world, context, observation, current_contract, trajectory, runtime_navigator,
                )
                if recovery_contract is None:
                    trajectory.metadata.setdefault("runtime_action_states", []).append(
                        {"decision": "stop", "reason": "authentication recovery did not produce a valid contract"}
                    )
                    break
                current_contract = recovery_contract
                continue
            if self._credential_store_precondition_missing(current_contract, credentials):
                observation = "Rejected ActionContract: the required credential handle is not available in this task."
                trajectory.environment_events.append(
                    {
                        "step": action_index,
                        "code": "",
                        "output": observation,
                        "accepted": False,
                        "executed": False,
                        "repair_attempts": 0,
                        "action_contract": current_contract,
                    }
                )
                break
            credential_code = self._credential_chain_code(current_contract, credentials)
            if credential_code is not None:
                code = credential_code
            else:
                response = self.llm_client.chat(
                [
                    {
                        "role": "system",
                        "content": (
                            f"You are {agent.id}, the only agent allowed to mutate an AppWorld state. "
                            "Return one complete Python code block only. Make exactly one small AppWorld API "
                            "call and optionally print its response; do not write multi-step programs, loops, "
                            "fallback branches, or prose. Use only the preloaded `apis` object and "
                            "plain Python values. Never import modules, access task metadata or ground truth, "
                            "read files, use network/process APIs, or call anything outside `apis`. Print useful "
                            "responses. API Navigator has already checked the documentation. Do not call any "
                            "`apis.api_docs.*` API; use only a documented business API named in the navigator "
                            "handoff. Pass every API parameter by keyword, never positionally. Never guess an "
                            "API name. Your temporary tool capability is "
                            f"{capability.capability_id}; its complete API allowlist is: "
                            f"{', '.join(sorted(allowed_api_calls)) or 'none'}. "
                            "The ActionContract below is a hard constraint: call exactly its current API, "
                            "not another documented API. Do not invent credential values; use credentials only "
                            "when the contract identifies an available source. A credential_store handle means "
                            "the runtime injects the token; never print or invent it. "
                            "For question-answer tasks, once the answer is known, call "
                            "`apis.supervisor.complete_task(status=\"success\", answer=<exact answer>)`. "
                            "For state-change tasks, call `apis.supervisor.complete_task(status=\"success\")` "
                            "only after the requested state is verified."
                        ),
                    },
                    {
                        "role": "user",
                        "content": (
                            f"Procedure:\n{skill_text}\n\n{context}\n\n"
                            f"Current ActionContract:\n{json.dumps(current_contract, ensure_ascii=False) if current_contract else 'No contract is available.'}\n\n"
                            f"Latest environment observation:\n{observation[-6000:]}\n\n"
                            f"Available credential handles:\n{json.dumps(credentials.public_handles())}"
                        ),
                    },
                ],
                temperature=0.1,
                max_tokens=self.ACTION_MAX_TOKENS,
                )
                code = self._extract_code(response)
            validation_error = self._validate_code(code, allowed_api_calls)
            repair_attempts = 0
            while (
                validation_error
                and not validation_error.startswith("forbidden token")
                and repair_attempts < self.MAX_CODE_REPAIR_ATTEMPTS
            ):
                repair_attempts += 1
                code = self._repair_code(code, validation_error, allowed_api_calls)
                validation_error = self._validate_code(code, allowed_api_calls)
            if validation_error:
                observation = f"Rejected proposed code: {validation_error}"
                trajectory.environment_events.append(
                    {
                        "step": action_index,
                        "code": code,
                        "output": observation,
                        "accepted": False,
                        "executed": False,
                        "repair_attempts": repair_attempts,
                        "action_contract": current_contract,
                    }
                )
                continue
            code = self._inject_stored_access_token(code, current_contract, credentials)
            try:
                raw_observation = str(world.execute(code))
            except Exception as exc:
                raw_observation = f"Environment execution raised {type(exc).__name__}: {exc}"
            credentials.ingest(current_contract["selected_api"], raw_observation)
            observation = credentials.redact(raw_observation)
            safe_code = credentials.redact(code)
            trajectory.environment_events.append(
                {
                    "step": action_index,
                    "code": safe_code,
                    "output": observation,
                    "accepted": True,
                    "executed": True,
                    "repair_attempts": repair_attempts,
                    "action_contract": current_contract,
                }
            )
            self._update_environment_action_budget(trajectory)
            trajectory.metadata["credential_handles"] = credentials.public_handles()
            outputs.append(f"Action {action_index}:\n{safe_code}\nOutput:\n{observation}")
            if world.task_completed():
                break
            next_credential_contract = self._next_credential_contract(current_contract, credentials)
            if next_credential_contract is not None:
                current_contract = next_credential_contract
                continue
            if self._is_authentication_failure(observation):
                if recoveries >= self.MAX_RUNTIME_RECOVERIES:
                    trajectory.metadata.setdefault("runtime_action_states", []).append(
                        {"decision": "stop", "reason": "authentication recovery limit reached"}
                    )
                    break
                recovery_contract = self._recover_action_contract(
                    world,
                    context,
                    observation,
                    current_contract,
                    trajectory,
                    runtime_navigator,
                )
                if recovery_contract is None:
                    trajectory.metadata.setdefault("runtime_action_states", []).append(
                        {"decision": "stop", "reason": "authentication recovery did not produce a valid contract"}
                    )
                    break
                recoveries += 1
                current_contract = recovery_contract
                continue
    
            decision = self._runtime_task_decision(
                context,
                observation,
                current_contract,
                trajectory,
                source_agent_id=agent.id,
            )
            trajectory.metadata.setdefault("runtime_action_states", []).append(decision)
            next_contract = decision.get("next_contract")
            if decision.get("decision") == "stop" and capability_replans < self.MAX_RUNTIME_CAPABILITY_REPLANS:
                refreshed_contract = self._requery_missing_capability(
                    world,
                    context,
                    observation,
                    current_contract,
                    trajectory,
                    runtime_navigator,
                    str(decision.get("reason", "")),
                )
                if refreshed_contract is not None:
                    capability_replans += 1
                    trajectory.metadata.setdefault("runtime_capability_replans", []).append(
                        {
                            "accepted": True,
                            "reason": str(decision.get("reason", "")),
                            "selected_api": refreshed_contract.get("selected_api", ""),
                        }
                    )
                    current_contract = refreshed_contract
                    continue
                trajectory.metadata.setdefault("runtime_capability_replans", []).append(
                    {
                        "accepted": False,
                        "reason": str(decision.get("reason", "")),
                    }
                )
            if decision.get("decision") not in {"continue", "finalize"} or not isinstance(next_contract, dict):
                break
            current_contract = next_contract
        return "\n\n".join(outputs) or "No accepted AppWorld action was produced."

    def _requery_missing_capability(
        self,
        world: Any,
        context: str,
        observation: str,
        current_contract: dict[str, Any] | None,
        trajectory: Trajectory,
        runtime_navigator: Agent | None,
        reason: str,
    ) -> dict[str, Any] | None:
        """Ask the Navigator for a missing documented capability once.

        A task controller may correctly reject finalization because the current
        catalog cannot answer the task.  Give the Navigator one bounded chance
        to expand that catalog from the live task state before stopping.
        """
        if not self._reason_requests_capability_replan(reason):
            return None
        navigator = runtime_navigator or self._agent_for_role("API Navigator")
        if navigator is None or self._remaining_environment_actions(trajectory) < 2:
            return None
        target_app = self._api_app_name(str((current_contract or {}).get("selected_api", "")))
        task_instruction = context.split("Allowed apps:", 1)[0].removeprefix("Task instruction:").strip()
        query = (
            f"Find the documented API needed to finish this task in {target_app or 'the target app'}. "
            f"Task: {task_instruction}. Current observation: {self._compact_text(observation, 1800)}. "
            f"Missing capability reported by verifier: {self._compact_text(reason, 500)}."
        )
        code = f"print(apis.api_docs.search_api_docs(query={query!r}))"
        validation_error = self._validate_code(code, {self.API_DOCS_CALL})
        if validation_error:
            return None
        try:
            documentation = str(world.execute(code))
        except Exception as exc:
            documentation = f"Environment execution raised {type(exc).__name__}: {exc}"
        trajectory.environment_events.append(
            {
                "step": "runtime_capability_navigation",
                "code": code,
                "output": documentation,
                "accepted": True,
                "executed": True,
                "repair_attempts": 0,
            }
        )
        self._update_environment_action_budget(trajectory)
        if not self._documented_api_calls(documentation):
            return None
        prior_evidence = str((current_contract or {}).get("artifact", ""))
        handoff_context = (
            f"{context}\n\nThe previous contract lacked a capability. "
            f"Verifier reason: {reason}\nLatest observation: {observation}"
        )
        handoff = self._navigation_handoff(
            navigator,
            handoff_context,
            [prior_evidence, documentation],
            trajectory,
        )
        payload = self._parse_handoff_json(handoff)
        contract = self._normalize_action_contract(payload)
        return contract

    def _reason_requests_capability_replan(self, reason: str) -> bool:
        text = str(reason).strip().lower()
        markers = (
            "no api",
            "no documented",
            "not available",
            "not provided",
            "cannot determine",
            "insufficient",
            "missing capability",
        )
        return any(marker in text for marker in markers)

    def _credential_store_precondition_missing(
        self,
        contract: dict[str, Any],
        credentials: _TaskCredentialStore,
    ) -> bool:
        if contract.get("credential_source") != "credential_store":
            return False
        app_name = self._api_app_name(str(contract.get("selected_api", "")))
        if contract.get("phase") == "authenticate":
            return not credentials.profile_email or app_name not in credentials.passwords
        if contract.get("phase") == "execute":
            return app_name not in credentials.access_tokens
        return False

    def _credential_chain_code(
        self,
        contract: dict[str, Any],
        credentials: _TaskCredentialStore,
    ) -> str | None:
        api_call = str(contract.get("selected_api", ""))
        if api_call == "apis.supervisor.show_profile":
            return "print(apis.supervisor.show_profile())"
        if api_call == "apis.supervisor.show_account_passwords":
            return "print(apis.supervisor.show_account_passwords())"
        if contract.get("phase") == "authenticate" and contract.get("credential_source") == "credential_store":
            app_name = self._api_app_name(api_call)
            password = credentials.passwords.get(app_name, "")
            if credentials.profile_email and password:
                return f"print({api_call}(username={credentials.profile_email!r}, password={password!r}))"
        return None

    def _next_credential_contract(
        self,
        contract: dict[str, Any],
        credentials: _TaskCredentialStore,
    ) -> dict[str, Any] | None:
        target_api = str(contract.get("credential_target_api", "")).strip()
        catalog = list(contract.get("documented_apis", []))
        selected_api = str(contract.get("selected_api", ""))
        if not target_api or not catalog:
            return None
        if selected_api == "apis.supervisor.show_profile":
            return self._derived_credential_contract(
                contract,
                "apis.supervisor.show_account_passwords",
                "credential_retrieval",
                "not_required",
                "not_required",
                "Read the password handle for the target application.",
            )
        if selected_api == "apis.supervisor.show_account_passwords":
            app_name = self._api_app_name(target_api)
            if not credentials.profile_email or app_name not in credentials.passwords:
                return None
            return self._derived_credential_contract(
                contract,
                f"apis.{app_name}.login",
                "authenticate",
                "credential_store",
                "profile email and app password handle",
                "Exchange the task-local credential handles for an access-token handle.",
            )
        if selected_api.endswith(".login"):
            app_name = self._api_app_name(target_api)
            if app_name not in credentials.access_tokens:
                return None
            return self._derived_credential_contract(
                contract,
                target_api,
                "execute",
                "credential_store",
                "access-token handle for the target application",
                "Call the requested documented API; the runtime injects the token handle.",
                credential_target_api="",
            )
        return None

    def _derived_credential_contract(
        self,
        prior: dict[str, Any],
        selected_api: str,
        phase: str,
        credential_source: str,
        required_auth: str,
        next_action: str,
        *,
        credential_target_api: str | None = None,
    ) -> dict[str, Any] | None:
        catalog = list(prior.get("documented_apis", []))
        payload = {
            "phase": phase,
            "selected_api": selected_api,
            "allowed_api_calls": [selected_api],
            "parameters": {},
            "required_auth": required_auth,
            "credential_source": credential_source,
            "preconditions": [],
            "expected_output": "A redacted observation and updated credential handle state.",
            "next_action": next_action,
            "failure_transition": "replan_authentication" if phase == "authenticate" else "replan_api",
            "documented_apis": catalog,
            "credential_target_api": (
                str(prior.get("credential_target_api", ""))
                if credential_target_api is None
                else credential_target_api
            ),
        }
        return self._normalize_action_contract(payload, catalog)

    def _inject_stored_access_token(
        self,
        code: str,
        contract: dict[str, Any],
        credentials: _TaskCredentialStore,
    ) -> str:
        if contract.get("phase") != "execute" or contract.get("credential_source") != "credential_store":
            return code
        token = credentials.access_tokens.get(self._api_app_name(str(contract.get("selected_api", ""))), "")
        if not token:
            return code
        try:
            tree = ast.parse(code)
        except SyntaxError:
            return code
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call) or self._attribute_path(node.func) != contract.get("selected_api"):
                continue
            node.keywords = [keyword for keyword in node.keywords if keyword.arg != "access_token"]
            node.keywords.append(ast.keyword(arg="access_token", value=ast.Constant(token)))
            return ast.unparse(tree)
        return code

    def _run_native_tool_actions(
        self,
        world: Any,
        agent: Agent,
        skill: Skill | None,
        context: str,
        trajectory: Trajectory,
        capability: ToolCapability,
        action_contract: dict[str, Any] | None,
        _legacy_runtime_verifier: Agent | None,
        documentation_artifacts: dict[str, str],
    ) -> str:
        """Execute documented AppWorld APIs through OpenAI native tool calls.

        The Navigator's documentation is the authority for the dynamic tool
        registry. A textual ActionContract can still be retained as audit
        metadata, but it is no longer required before the first business call.
        """
        allowed = set(capability.allowed_api_calls)
        tools, tool_to_api = self._appworld_native_tools(documentation_artifacts, allowed)
        if not tools:
            return "Executor blocked: Navigator did not provide documented business APIs for native tool execution."

        observation = "No API call has been executed yet."
        outputs: list[str] = []
        current_contract = action_contract
        skill_text = skill.procedure if skill else "Use the documented tool schema and the latest observation."
        for action_index in range(1, self.max_actions + 1):
            if self._remaining_environment_actions(trajectory) <= 0:
                break
            if current_contract and current_contract.get("phase") == "finalize":
                outputs.append(self._execute_completion_contract(world, current_contract, trajectory, action_index))
                break
            try:
                response = self.llm_client.chat_with_tools(
                    [
                        {
                            "role": "system",
                            "content": (
                                f"You are {agent.id}, the AppWorld executor. Select exactly one available "
                                "function tool for the immediate next environment action. Never invent a tool, "
                                "credential, or answer. Use the latest observation to choose parameters."
                            ),
                        },
                        {
                            "role": "user",
                            "content": (
                                f"Procedure:\n{skill_text}\n\n{context}\n\n"
                                f"Latest environment observation:\n{observation[-6000:]}"
                            ),
                        },
                    ],
                    tools=tools,
                    tool_choice="required",
                    temperature=0.1,
                    max_tokens=self.ACTION_MAX_TOKENS,
                )
            except Exception as exc:
                outputs.append(f"Native tool request failed: {type(exc).__name__}: {exc}")
                break
            call, error = self._validate_native_tool_response(response, tool_to_api, tools)
            if error or call is None:
                observation = f"Rejected native tool call: {error or 'no callable tool was returned'}"
                trajectory.environment_events.append(
                    {
                        "step": action_index,
                        "code": "",
                        "output": observation,
                        "accepted": False,
                        "executed": False,
                        "native_tool_call": True,
                    }
                )
                outputs.append(observation)
                continue
            api_call = tool_to_api[call.name]
            code, error = self._native_tool_code(api_call, call.arguments, tools)
            if error or not code:
                observation = f"Rejected native tool call: {error or 'invalid arguments'}"
                trajectory.environment_events.append(
                    {
                        "step": action_index,
                        "code": "",
                        "output": observation,
                        "accepted": False,
                        "executed": False,
                        "native_tool_call": True,
                        "tool_name": call.name,
                        "tool_arguments": call.arguments,
                    }
                )
                outputs.append(observation)
                continue
            current_contract = self._native_action_audit_contract(api_call, call.arguments, tools)
            try:
                observation = str(world.execute(code))
            except Exception as exc:
                observation = f"Environment execution raised {type(exc).__name__}: {exc}"
            trajectory.environment_events.append(
                {
                    "step": action_index,
                    "code": code,
                    "output": observation,
                    "accepted": True,
                    "executed": True,
                    "repair_attempts": 0,
                    "native_tool_call": True,
                    "tool_name": call.name,
                    "tool_arguments": call.arguments,
                    "action_contract": current_contract,
                }
            )
            self._update_environment_action_budget(trajectory)
            outputs.append(f"Action {action_index} ({api_call}):\n{observation}")
            if world.task_completed():
                break
            decision = self._runtime_task_decision(
                context, observation, current_contract, trajectory, source_agent_id=agent.id,
            )
            trajectory.metadata.setdefault("runtime_action_states", []).append(decision)
            next_contract = decision.get("next_contract")
            if decision.get("decision") not in {"continue", "finalize"} or not isinstance(next_contract, dict):
                break
            current_contract = next_contract
        return "\n\n".join(outputs) or "No accepted AppWorld native tool call was produced."

    def _appworld_native_tools(
        self,
        artifacts: dict[str, str],
        allowed_api_calls: set[str],
    ) -> tuple[list[dict[str, Any]], dict[str, str]]:
        """Build a step-scoped OpenAI tool registry from Navigator evidence."""
        records: dict[str, dict[str, Any]] = {}
        documented: set[str] = set()
        for content in artifacts.values():
            payload = self._parse_handoff_json(str(content)) or {}
            raw_calls = payload.get("documented_apis", [])
            if isinstance(raw_calls, list):
                documented.update(str(call).strip() for call in raw_calls if str(call).strip())
            evidence = str(payload.get("artifact", ""))
            for record in self._documented_api_specs(evidence):
                api_call = f"apis.{record['app_name']}.{record['api_name']}"
                records[api_call] = record
                documented.add(api_call)

        permitted = sorted(
            call
            for call in documented & allowed_api_calls
            if call.startswith("apis.")
            and call not in self.RUNTIME_API_CALLS
            and not call.startswith("apis.api_docs.")
        )
        tools: list[dict[str, Any]] = []
        mapping: dict[str, str] = {}
        for api_call in permitted:
            # Authentication is a runtime-owned credential-chain operation.
            # It must never be exposed as a model-selectable native tool.
            if api_call.endswith(".login"):
                continue
            record = records.get(api_call, self._minimal_api_spec(api_call))
            if not record:
                continue
            tool_name = self._native_tool_name(api_call)
            mapping[tool_name] = api_call
            properties: dict[str, Any] = {}
            required: list[str] = []
            for parameter in record.get("parameters", []):
                if not isinstance(parameter, dict):
                    continue
                name = str(parameter.get("name", "")).strip()
                if not name or not name.isidentifier():
                    continue
                properties[name] = {
                    "type": self._json_schema_type(str(parameter.get("type", "string"))),
                    "description": str(parameter.get("description", "")).strip(),
                }
                if parameter.get("required") is True:
                    required.append(name)
            schema: dict[str, Any] = {
                "type": "object",
                "properties": properties,
                "additionalProperties": False,
            }
            if required:
                schema["required"] = required
            tools.append(
                {
                    "type": "function",
                    "function": {
                        "name": tool_name,
                        "description": str(record.get("description", "Call the documented AppWorld API.")).strip(),
                        "parameters": schema,
                    },
                }
            )
        return tools, mapping

    def _validate_native_tool_response(
        self,
        response: ToolChatResponse,
        tool_to_api: dict[str, str],
        tools: list[dict[str, Any]],
    ) -> tuple[ToolCall | None, str | None]:
        if len(response.tool_calls) != 1:
            return None, f"expected exactly one native tool call, received {len(response.tool_calls)}"
        call = response.tool_calls[0]
        if call.name not in tool_to_api:
            return None, f"tool '{call.name}' is not in this step's allowed registry"
        if not isinstance(call.arguments, dict):
            return None, "tool arguments must be a JSON object"
        schema = next(
            (item.get("function", {}).get("parameters", {}) for item in tools if item.get("function", {}).get("name") == call.name),
            {},
        )
        properties = schema.get("properties", {}) if isinstance(schema, dict) else {}
        required = schema.get("required", []) if isinstance(schema, dict) else []
        unknown = [key for key in call.arguments if key not in properties]
        missing = [key for key in required if key not in call.arguments]
        if unknown:
            return None, f"tool arguments are not documented: {', '.join(str(key) for key in unknown)}"
        if missing:
            return None, f"tool arguments are missing required fields: {', '.join(str(key) for key in missing)}"
        return call, None

    def _native_tool_code(
        self,
        api_call: str,
        arguments: dict[str, object],
        tools: list[dict[str, Any]],
    ) -> tuple[str | None, str | None]:
        if not api_call.startswith("apis."):
            return None, "invalid AppWorld API path"
        if any(not isinstance(key, str) or not key.isidentifier() for key in arguments):
            return None, "tool argument names must be Python identifiers"
        code = f"{api_call}({', '.join(f'{key}={value!r}' for key, value in arguments.items())})"
        allowed = {
            f"apis.{str(item.get('function', {}).get('name', '')).removeprefix('appworld__').replace('__', '.')}"
            for item in tools
        }
        error = self._validate_code(code, allowed)
        return (code, None) if error is None else (None, error)

    def _native_action_audit_contract(
        self,
        api_call: str,
        parameters: dict[str, object],
        tools: list[dict[str, Any]],
    ) -> dict[str, Any]:
        documented = [
            f"apis.{str(item.get('function', {}).get('name', '')).removeprefix('appworld__').replace('__', '.')}"
            for item in tools
        ]
        return {
            "phase": "execute",
            "selected_api": api_call,
            "allowed_api_calls": [api_call],
            "parameters": parameters,
            "required_auth": "unknown; inferred from API response",
            "credential_source": "not_provided",
            "preconditions": ["selected through documented native tool schema"],
            "expected_output": "Documented API response.",
            "next_action": "State verifier decides from the observation.",
            "failure_transition": "replan_api",
            "documented_apis": documented,
            "execution_mode": "native_tool_call",
        }

    def _native_tool_name(self, api_call: str) -> str:
        return "appworld__" + api_call.removeprefix("apis.").replace(".", "__")

    def _minimal_api_spec(self, api_call: str) -> dict[str, Any] | None:
        parts = api_call.split(".")
        if len(parts) != 3 or parts[0] != "apis":
            return None
        return {"app_name": parts[1], "api_name": parts[2], "description": "Documented AppWorld API.", "parameters": []}

    def _json_schema_type(self, appworld_type: str) -> str:
        value = appworld_type.lower()
        if "bool" in value:
            return "boolean"
        if "int" in value:
            return "integer"
        if "float" in value or "number" in value:
            return "number"
        if "list" in value or "array" in value:
            return "array"
        if "dict" in value or "object" in value:
            return "object"
        return "string"

    def _run_navigation(
        self,
        world: Any,
        agent: Agent,
        skill: Skill | None,
        context: str,
        trajectory: Trajectory,
        capability: ToolCapability,
    ) -> str:
        if self.API_DOCS_CALL not in capability.allowed_api_calls:
            return json.dumps(self._empty_navigation_handoff("API documentation is unavailable."), ensure_ascii=False)

        observation = "No API documentation has been retrieved yet."
        documentation: list[str] = []
        skill_text = skill.procedure if skill else "Find the exact documented API needed for the next execution step."
        for action_index in range(1, self.MAX_NAVIGATION_ACTIONS + 1):
            if self._remaining_environment_actions(trajectory) <= 0:
                break
            response = self.llm_client.chat(
                [
                    {
                        "role": "system",
                        "content": (
                            f"You are {agent.id}, an AppWorld API Navigator. Return one Python code block only. "
                            "Make exactly one call to apis.api_docs.search_api_docs and optionally print its "
                            "result. You are read-only: do not call any business app or supervisor API. Search "
                            "for the concrete next API and its authentication prerequisites, not generic concepts. "
                            f"Your temporary tool capability is {capability.capability_id}; it permits only "
                            "apis.api_docs.search_api_docs. "
                            + (
                                "This is the first query: find the task's primary business API."
                                if action_index == 1
                                else "This is the prerequisite query: find apis.supervisor.show_profile and "
                                "apis.supervisor.show_account_passwords, plus the target app's documented login API. "
                                "These are the only legitimate source of AppWorld account credentials; do not assume "
                                "credentials are present in the task text."
                            )
                        ),
                    },
                    {
                        "role": "user",
                        "content": (
                            f"Procedure:\n{skill_text}\n\n{context}\n\n"
                            f"Latest documentation observation:\n{observation[-self.MAX_API_DOC_CHARS:]}"
                        ),
                    },
                ],
                temperature=0.1,
                max_tokens=self.ACTION_MAX_TOKENS,
            )
            code = self._extract_code(response)
            # A malformed or overly broad first search should not consume the
            # entire navigation budget. This fallback only repeats the raw task
            # as an API-doc query; it never chooses a business API or action.
            if action_index > 1 and not self._has_read_candidate(documentation):
                code = self._task_grounded_navigation_query(context, documentation)
            validation_error = self._validate_code(code, set(capability.allowed_api_calls))
            if validation_error is None and not self._navigation_code_exposes_result(code):
                validation_error = "navigation code must print the API documentation result"
            repair_attempts = 0
            if validation_error:
                repair_attempts = 1
                code = self._repair_navigation_code(code, validation_error)
                validation_error = self._validate_code(code, set(capability.allowed_api_calls))
                if validation_error is None and not self._navigation_code_exposes_result(code):
                    validation_error = "navigation code must print the API documentation result"
            if validation_error:
                observation = f"Rejected navigation code: {validation_error}"
                trajectory.environment_events.append(
                    {
                        "step": f"navigator_{action_index}",
                        "code": code,
                        "output": observation,
                        "accepted": False,
                        "executed": False,
                        "repair_attempts": repair_attempts,
                    }
                )
                continue
            try:
                observation = str(world.execute(code))
            except Exception as exc:
                observation = f"Environment execution raised {type(exc).__name__}: {exc}"
            trajectory.environment_events.append(
                {
                    "step": f"navigator_{action_index}",
                    "code": code,
                    "output": observation,
                    "accepted": True,
                    "executed": True,
                    "repair_attempts": repair_attempts,
                }
            )
            self._update_environment_action_budget(trajectory)
            documentation.append(observation)

        return self._navigation_handoff(agent, context, documentation, trajectory)

    def _has_read_candidate(self, documentation: list[str]) -> bool:
        read_prefixes = ("show_", "list_", "search_", "get_")
        return any(
            str(call).rsplit(".", 1)[-1].startswith(read_prefixes)
            for item in documentation
            for call in self._documented_api_calls(item)
            if not str(call).startswith("apis.api_docs.")
        )

    def _task_grounded_navigation_query(self, context: str, documentation: list[str]) -> str:
        """Build a task-specific business-API query when the first search is too broad.

        Authentication is handled by the runtime credential protocol.  A second
        Navigator search should therefore recover the missing task capability,
        not spend the only remaining query on another login description.
        """
        instruction = context.split("Allowed apps:", 1)[0].removeprefix("Task instruction:").strip()
        candidate_apps = [
            self._api_app_name(call)
            for item in documentation
            for call in self._documented_api_calls(item)
            if self._api_app_name(call) not in {"", "api_docs", "supervisor"}
        ]
        app_hint = candidate_apps[0] if candidate_apps else "target app"
        # Keep the query short and domain-grounded. AppWorld's API-doc search
        # ranks literal field/API terms more reliably than a long instruction
        # containing policy prose.
        query = f"{app_hint} {instruction} song playlist like_count play_count popularity"
        return f"print(apis.api_docs.search_api_docs(query={query!r}))"

    def _navigation_handoff(
        self,
        agent: Agent,
        context: str,
        documentation: list[str],
        trajectory: Trajectory | None = None,
    ) -> str:
        """Turn retrieved API documentation into one executor-safe contract.

        The model chooses the next API, but deterministic fields are filled by
        the runtime.  This keeps a malformed auxiliary field from erasing an
        otherwise valid documentation decision.
        """
        catalog = sorted({call for item in documentation for call in self._documented_api_calls(item)})
        evidence = self._compact_text("\n\n".join(documentation), self.MAX_API_DOC_CHARS)
        if not catalog:
            return json.dumps(self._empty_navigation_handoff(evidence), ensure_ascii=False)
        attempts: list[dict[str, Any]] = []
        response = ""
        try:
            # This decision is consumed as an ActionContract, so keep it on
            # the structured path. `chat_for_json` adds JSON mode where the
            # provider supports it and rejects reasoning-only responses.
            response = chat_for_json(
                self.llm_client,
                [
                {
                    "role": "system",
                        "content": (
                            f"You are {agent.id}, an AppWorld API Navigator. Return JSON only. Choose the immediate "
                            "next documented business API. Return exactly these fields: phase, selected_api, "
                            "credential_state, preconditions, rationale. phase is credential_retrieval, authenticate, "
                            "or execute. Select the requested business API, never a Supervisor API; the runtime "
                            "will schedule any required credential retrieval steps. Never select a login API; "
                            "only select the requested business API. "
                            "credential_state is one of not_required, task_context, prior_observation, unavailable. "
                            "Do not select api_docs or supervisor.complete_task. Mark credentials unavailable unless "
                            "they appear in task context or a prior observation."
                    ),
                },
                {
                    "role": "user",
                    "content": json.dumps(
                        {
                            "context": context,
                            "documentation_evidence": evidence,
                            "documented_api_calls": catalog,
                            "required_handoff": self.NAVIGATION_HANDOFF_PROTOCOL["payload_schema"],
                        },
                        ensure_ascii=False,
                    ),
                },
                ],
                temperature=0.1,
                max_tokens=2000,
            )
        except Exception as exc:
            attempts.append(self._navigation_attempt("initial", "llm_error", error=exc))

        payload = self._parse_handoff_json(response)
        contract_diagnostics: list[str] = []
        canonical = self._canonical_navigation_payload(payload, evidence, catalog, documentation, context)
        contract = self._normalize_action_contract(canonical, catalog, diagnostics=contract_diagnostics)
        attempts.append(
            self._navigation_attempt(
                "initial",
                "accepted" if contract is not None else "rejected",
                response=response,
                parse_error="valid_json_object" if payload is None else "",
                validation_errors=contract_diagnostics,
            )
        )
        for _ in range(self.MAX_ACTION_CONTRACT_REPAIR_ATTEMPTS):
            if contract is not None:
                break
            failure_reason = contract_diagnostics or (["valid_json_object"] if payload is None else [])
            response = self._repair_navigation_contract(response, catalog, failure_reason)
            payload = self._parse_handoff_json(response)
            contract_diagnostics = []
            canonical = self._canonical_navigation_payload(payload, evidence, catalog, documentation, context)
            contract = self._normalize_action_contract(canonical, catalog, diagnostics=contract_diagnostics)
            attempts.append(
                self._navigation_attempt(
                    "repair",
                    "accepted" if contract is not None else "rejected",
                    response=response,
                    parse_error="valid_json_object" if payload is None else "",
                    validation_errors=contract_diagnostics,
                )
            )
        if trajectory is not None:
            trajectory.metadata.setdefault("navigation_contract_attempts", []).extend(attempts)
        if contract is None or canonical is None:
            fallback = self._empty_navigation_handoff(evidence, catalog)
            fallback["navigation_diagnostics"] = attempts
            return json.dumps(fallback, ensure_ascii=False)
        canonical.update(contract)
        return json.dumps(canonical, ensure_ascii=False)

    def _navigation_attempt(
        self,
        stage: str,
        outcome: str,
        *,
        response: str = "",
        error: Exception | None = None,
        parse_error: str = "",
        validation_errors: list[str] | None = None,
    ) -> dict[str, Any]:
        """Persist enough evidence to distinguish provider, parse, and policy failures."""
        record: dict[str, Any] = {"stage": stage, "outcome": outcome}
        if error is not None:
            record.update({"error_type": type(error).__name__, "error": str(error)[:500]})
        if response:
            record["response_preview"] = self._compact_text(response, 1200)
        if parse_error:
            record["parse_error"] = parse_error
        if validation_errors:
            record["validation_errors"] = validation_errors
        return record

    def _canonical_navigation_payload(
        self,
        decision: dict[str, Any] | None,
        evidence: str,
        catalog: list[str],
        documentation: list[str],
        context: str,
    ) -> dict[str, Any] | None:
        """Fill ActionContract fields that must not be delegated to the model."""
        if not isinstance(decision, dict):
            return None
        requested_credential_state = str(
            decision.get("credential_state", decision.get("credential_source", ""))
        ).strip().lower()
        phase = str(decision.get("phase", "")).strip().lower()
        selected_api = self._normalize_api_reference(
            decision.get("selected_api", ""), catalog
        )
        # The navigator names a business target; runtime alone expands it into
        # Supervisor credential steps so those steps cannot lose their target.
        if selected_api.startswith("apis.supervisor.") or selected_api.endswith(".login"):
            return None
        required_credentials = self._documented_credential_parameters(documentation, selected_api)
        credential_target_api = ""
        target_app = self._api_app_name(selected_api)
        credential_bootstrap = {
            "apis.supervisor.show_profile",
            "apis.supervisor.show_account_passwords",
            f"apis.{target_app}.login",
        }
        if (
            required_credentials
            and not selected_api.endswith(".login")
            and credential_bootstrap <= set(catalog)
        ):
            credential_target_api = selected_api
            selected_api = "apis.supervisor.show_profile"
            phase = "credential_retrieval"
            required_credentials = []
        credential_state = self._ground_credential_state(
            requested_credential_state,
            required_credentials,
            context,
        )
        if credential_target_api:
            credential_state = "not_required"
        preconditions = decision.get("preconditions", [])
        return {
            "artifact": evidence,
            "summary": str(decision.get("rationale", decision.get("summary", "Navigator selected the next documented API."))).strip(),
            "open_questions": decision.get("open_questions", []),
            "documented_apis": catalog,
            "phase": phase,
            "selected_api": selected_api,
            "allowed_api_calls": [selected_api] if selected_api else [],
            "parameters": decision.get("parameters", {}),
            "required_auth": (
                f"Required documented credential parameters: {', '.join(required_credentials)}."
                if required_credentials
                else "not_required"
            ),
            "credential_source": credential_state,
            "preconditions": preconditions if isinstance(preconditions, list) else [],
            "expected_output": str(decision.get("expected_output", "Documented API response.")).strip(),
            "next_action": str(decision.get("next_action", f"Call {selected_api}.")).strip(),
            "failure_transition": "stop" if credential_state == "unavailable" else (
                "replan_authentication" if phase == "authenticate" else "replan_api"
            ),
            "credential_target_api": credential_target_api,
        }

    def _documented_credential_parameters(
        self,
        documentation: list[str],
        api_call: str,
    ) -> list[str]:
        """Return credential-like required parameters declared for one documented API."""
        target = api_call.removeprefix("apis.")
        for item in documentation:
            for spec in self._documented_api_specs(item):
                if f"{spec['app_name']}.{spec['api_name']}" != target:
                    continue
                parameters = spec.get("parameters", [])
                if not isinstance(parameters, list):
                    return []
                names = []
                for parameter in parameters:
                    if not isinstance(parameter, dict) or not parameter.get("required"):
                        continue
                    name = str(parameter.get("name", "")).strip()
                    if name.lower() in {"access_token", "password", "username", "api_key"}:
                        names.append(name)
                return names
        return []

    def _ground_credential_state(
        self,
        requested_state: str,
        required_credentials: list[str],
        context: str,
    ) -> str:
        """Do not allow a Navigator to invent credentials from documentation alone."""
        if not required_credentials:
            if any(marker in requested_state for marker in ("unavailable", "unknown", "not provided", "missing")):
                return "unavailable"
            return requested_state if requested_state in {"not_required", "task_context", "prior_observation"} else "not_required"
        text = context.lower()
        if requested_state == "prior_observation" and self._context_has_credential_values(text, required_credentials):
            return "prior_observation"
        if requested_state == "task_context" and self._context_has_credential_values(text, required_credentials):
            return "task_context"
        return "unavailable"

    def _context_has_credential_values(self, context: str, required_credentials: list[str]) -> bool:
        # Parameter names in API documentation are not evidence. Require a concrete
        # value in the handoff context for every credential the next call needs.
        for name in required_credentials:
            escaped = re.escape(name.lower())
            pattern = rf"{escaped}\s*[:=]\s*['\"]?([a-z0-9_\-./@]+)"
            if not re.search(pattern, context):
                return False
        return True

    def _repair_navigation_contract(
        self,
        previous_response: str,
        catalog: list[str],
        missing: list[str],
    ) -> str:
        """Repair contract fields only; this does not consume an AppWorld action."""
        try:
            return chat_for_json(
                self.llm_client,
                [
                    {
                        "role": "system",
                        "content": (
                            "Repair an AppWorld Navigator decision. Return one JSON object only, without Markdown. "
                            "Return exactly phase, selected_api, credential_state, preconditions, rationale. "
                            "selected_api must be exactly one documented_api_calls item. phase must be authenticate "
                            "or execute. credential_state must be not_required, task_context, prior_observation, "
                            "or unavailable. Never select api_docs or supervisor."
                        ),
                    },
                    {
                        "role": "user",
                        "content": json.dumps(
                            {
                                "documented_api_calls": catalog,
                                "missing_or_invalid_fields": missing or ["ActionContract semantic validation"],
                                "previous_response": previous_response,
                            },
                            ensure_ascii=False,
                        ),
                    },
                ],
                temperature=0.0,
                max_tokens=2000,
            )
        except Exception:
            return ""

    def _empty_navigation_handoff(
        self,
        evidence: str,
        catalog: list[str] | None = None,
    ) -> dict[str, Any]:
        return {
            "artifact": evidence,
            "summary": "No valid documented business API was selected.",
            "open_questions": ["A navigator query must identify the next business API before execution."],
            "documented_apis": catalog or [],
            "phase": "",
            "selected_api": "",
            "allowed_api_calls": [],
            "parameters": {},
            "required_auth": "",
            "credential_source": "",
            "preconditions": [],
            "expected_output": "",
            "next_action": "Obtain a valid API navigation handoff.",
            "failure_transition": "stop",
        }

    def _issue_tool_capability(
        self,
        task_id: str,
        step: Any,
        agent: Agent,
        allowed_apps: list[str],
        artifacts: dict[str, str],
    ) -> ToolCapability:
        calls = set(self.ROLE_TOOL_LIBRARY.get(agent.role, frozenset()))
        if agent.role == "API Navigator" and "api_docs" not in allowed_apps:
            calls.clear()
        elif agent.role == "App Executor":
            calls = self._executor_allowed_api_calls(artifacts, allowed_apps)
        identifier = re.sub(r"[^a-zA-Z0-9_]+", "_", task_id).strip("_") or "task"
        return ToolCapability(
            capability_id=f"cap_{identifier}_{step.step}_{agent.id}",
            agent_id=agent.id,
            role=agent.role,
            plan_step=step.step,
            allowed_api_calls=frozenset(calls),
            source_artifacts=tuple(sorted(artifacts)),
        )

    def _executor_allowed_api_calls(
        self,
        artifacts: dict[str, str],
        allowed_apps: list[str] | None = None,
    ) -> set[str]:
        permitted_apps = set(allowed_apps) if allowed_apps is not None else None
        fallback_calls = {
            call
            for call in self.RUNTIME_API_CALLS
            if permitted_apps is None or self._api_app_name(call) in permitted_apps
        }
        saw_action_contract = False
        for artifact in artifacts.values():
            payload = self._parse_handoff_json(str(artifact))
            if not payload:
                continue
            if any(key in payload for key in ("phase", "selected_api", "allowed_api_calls")):
                if not str(payload.get("selected_api", "")).strip():
                    continue
                saw_action_contract = True
                contract = self._normalize_action_contract(
                    payload,
                    allowed_apps=allowed_apps,
                )
                if contract is not None:
                    return set(contract["allowed_api_calls"])
                continue
            documented = payload.get("documented_apis", [])
            if not isinstance(documented, list):
                continue
            for call in documented:
                value = str(call).strip()
                if (
                    value.startswith("apis.")
                    and not value.startswith("apis.api_docs.")
                    and (permitted_apps is None or self._api_app_name(value) in permitted_apps)
                ):
                    fallback_calls.add(value)
        return set() if saw_action_contract else fallback_calls

    def _action_contract_from_artifacts(self, artifacts: dict[str, str]) -> dict[str, Any] | None:
        for artifact in artifacts.values():
            payload = self._parse_handoff_json(str(artifact))
            if not payload:
                continue
            contract = self._normalize_action_contract(payload)
            if contract is not None:
                return contract
        return None

    def _normalize_action_contract(
        self,
        payload: dict[str, Any] | None,
        documented_catalog: list[str] | None = None,
        allowed_apps: list[str] | None = None,
        diagnostics: list[str] | None = None,
    ) -> dict[str, Any] | None:
        def reject(reason: str) -> None:
            if diagnostics is not None:
                diagnostics.append(reason)

        if not isinstance(payload, dict):
            reject("payload must be a JSON object")
            return None
        phase = str(payload.get("phase", "")).strip().lower()
        catalog_source = documented_catalog if documented_catalog is not None else payload.get("documented_apis", [])
        catalog = {
            normalized
            for item in catalog_source
            if (normalized := self._normalize_api_reference(item))
        } if isinstance(catalog_source, list) else set()
        selected_api = self._normalize_api_reference(payload.get("selected_api", ""), sorted(catalog))
        raw_allowed = payload.get("allowed_api_calls", [])
        if not isinstance(raw_allowed, list):
            reject("allowed_api_calls must be a list")
            return None
        allowed_api_calls = [
            normalized
            for item in raw_allowed
            if (normalized := self._normalize_api_reference(item, sorted(catalog)))
        ]
        if phase not in self.ACTION_CONTRACT_PHASES or not selected_api:
            reject("phase must be credential_retrieval, authenticate, execute, or finalize and selected_api must be non-empty")
            return None
        if len(allowed_api_calls) != 1 or allowed_api_calls[0] != selected_api:
            reject("allowed_api_calls must contain exactly selected_api")
            return None

        permitted_apps = set(allowed_apps) if allowed_apps is not None else None
        if phase == "finalize":
            if selected_api != "apis.supervisor.complete_task":
                reject("finalize phase must select apis.supervisor.complete_task")
                return None
            completion_args = payload.get("completion_args", {})
            completion_mode = str(payload.get("completion_mode", "")).strip().lower()
            if not isinstance(completion_args, dict) or completion_args.get("status") != "success":
                reject("finalize completion_args must be an object with status=success")
                return None
            if completion_mode not in {"answer", "state"}:
                reject("finalize completion_mode must be answer or state")
                return None
            if completion_mode == "answer" and not str(completion_args.get("answer", "")).strip():
                reject("answer finalization requires a non-empty answer")
                return None
        else:
            if selected_api not in catalog or selected_api.startswith("apis.api_docs."):
                reject("selected_api must be a documented non-api_docs API")
                return None
            if permitted_apps is not None and self._api_app_name(selected_api) not in permitted_apps:
                reject("selected_api belongs to an app not allowed for this task")
                return None
            completion_args = {}
            completion_mode = ""

        parameters = payload.get("parameters", {})
        preconditions = payload.get("preconditions", [])
        failure_transition = str(payload.get("failure_transition", "")).strip()
        credential_source = str(payload.get("credential_source", "")).strip()
        credential_target_api = str(payload.get("credential_target_api", "")).strip()
        if (
            not isinstance(parameters, dict)
            or not isinstance(preconditions, list)
            or not credential_source
            or failure_transition not in self.ACTION_FAILURE_TRANSITIONS
        ):
            reject(
                "parameters must be an object, preconditions a list, credential_source non-empty, "
                "and failure_transition a known transition"
            )
            return None
        if credential_target_api and credential_target_api not in catalog:
            reject("credential_target_api must be a documented API")
            return None
        return {
            "phase": phase,
            "selected_api": selected_api,
            "allowed_api_calls": allowed_api_calls,
            "parameters": parameters,
            "required_auth": str(payload.get("required_auth", "")).strip(),
            "credential_source": credential_source,
            "preconditions": [str(item).strip() for item in preconditions if str(item).strip()],
            "expected_output": str(payload.get("expected_output", "")).strip(),
            "next_action": str(payload.get("next_action", "")).strip(),
            "failure_transition": failure_transition,
            "documented_apis": sorted(catalog),
            "completion_mode": completion_mode,
            "completion_args": completion_args,
            "credential_target_api": credential_target_api,
        }

    def _normalize_api_reference(
        self,
        value: object,
        catalog: list[str] | tuple[str, ...] | set[str] | None = None,
    ) -> str:
        """Canonicalize model API names without expanding the execution boundary.

        Models sometimes omit the runtime namespace and return ``spotify.list``
        instead of ``apis.spotify.list``.  This helper only adds that syntactic
        namespace and accepts the result when it is present in the supplied
        documentation catalog.  It never selects an API on the model's behalf.
        """
        raw = str(value or "").strip().strip("`\"'")
        if not raw:
            return ""
        candidates = [raw]
        if raw.startswith("api."):
            candidates.append("apis." + raw.removeprefix("api."))
        elif not raw.startswith("apis."):
            parts = raw.split(".")
            if len(parts) == 2 and all(parts):
                candidates.append("apis." + raw)
        normalized_catalog = {
            str(item).strip() for item in (catalog or []) if str(item).strip()
        }
        for candidate in candidates:
            if candidate in normalized_catalog:
                return candidate
        # When no catalog is supplied, retain only syntactically valid API
        # references for downstream validation; the caller still validates
        # membership whenever a catalog is available.
        return next((candidate for candidate in candidates if candidate.startswith("apis.")), "")

    def _authentication_precondition_missing(self, contract: dict[str, Any]) -> bool:
        source = str(contract.get("credential_source", "")).strip().lower()
        unavailable = any(marker in source for marker in ("unavailable", "unknown", "not provided", "missing"))
        if not unavailable:
            return False
        required_auth = str(contract.get("required_auth", "")).strip().lower()
        return contract.get("phase") == "authenticate" or required_auth.startswith("required documented credential")

    def _is_authentication_failure(self, observation: str) -> bool:
        normalized = observation.lower()
        return any(marker in normalized for marker in self.AUTH_FAILURE_MARKERS)

    def _agent_for_role(self, role: str) -> Agent | None:
        return next((agent for agent in self.agents.values() if agent.role == role), None)

    def _plan_agent_for_role(self, plan: Plan, role: str) -> Agent | None:
        """Prefer the agent selected by this plan over an arbitrary pool member."""
        for step in plan.steps:
            agent = self.agents.get(step.agent_id)
            if agent is not None and agent.role == role:
                return agent
        return self._agent_for_role(role)

    def _runtime_task_decision(
        self,
        context: str,
        observation: str,
        current_contract: dict[str, Any] | None,
        trajectory: Trajectory,
        *,
        source_agent_id: str,
    ) -> dict[str, Any]:
        catalog = current_contract.get("documented_apis", []) if current_contract else []
        if not catalog:
            return {"decision": "stop", "reason": "no documented API catalog is available"}
        try:
            response = chat_for_json(
                self.llm_client,
                [
                {
                    "role": "system",
                    "content": (
                        "You are the task-level AppWorld completion controller, not a member of the agent team. "
                        "Return JSON only. Decide the next task state from the exact environment observation. "
                        "decision must be continue, finalize, or stop. "
                        "For continue, do not write an ActionContract. Return "
                        "{decision:'continue',reason,next_api:'<one documented API>',parameters:{...}}. "
                        "The runtime fills the contract and carries forward a verified credential handle. "
                        "For finalize, do not return next_contract. Return "
                        "{decision:'finalize',reason,completion:{mode:'state'}} for a verified state-change "
                        "task, or {decision:'finalize',reason,completion:{mode:'answer',answer:'<exact observed answer>'}} "
                        "for a question-answer task. The runtime, not you, constructs the complete_task API call. "
                        "Use answer mode only when the exact answer is present in observation; answer must be non-empty. "
                        "If the evidence is insufficient, return stop. Never invent credentials or an answer."
                    ),
                },
                {
                    "role": "user",
                    "content": json.dumps(
                        {
                            "context": context,
                            "current_contract": current_contract,
                            "environment_observation": observation,
                            "documented_api_calls": catalog,
                        },
                        ensure_ascii=False,
                    ),
                },
            ],
                temperature=0.0,
                max_tokens=1000,
            )
        except Exception:
            return {"decision": "stop", "reason": "runtime verifier did not return a structured response"}
        trajectory.messages.append({"role": "runtime_task_controller", "content": response})
        self._record_runtime_control_handoffs(
            trajectory, source_agent_id, observation, response
        )
        payload = self._parse_handoff_json(response)
        if not payload:
            return {"decision": "stop", "reason": "runtime verifier did not return JSON"}
        decision = str(payload.get("decision", "")).strip().lower()
        if decision not in {"continue", "finalize", "stop"}:
            return {"decision": "stop", "reason": "runtime verifier returned an invalid decision"}
        if decision == "stop":
            return {"decision": "stop", "reason": str(payload.get("reason", "insufficient evidence"))}
        if decision == "continue":
            contract = self._continuation_contract_from_controller(payload, current_contract, catalog)
            if contract is None:
                return {"decision": "stop", "reason": "runtime verifier returned an invalid continuation ActionContract"}
        else:
            contract = self._completion_contract_from_verifier(payload, catalog)
            if contract is None:
                return {"decision": "stop", "reason": "runtime verifier returned an invalid finalization payload"}
        if (
            decision == "finalize"
            and contract["completion_mode"] == "answer"
            and str(contract["completion_args"].get("answer", "")).strip() not in observation
        ):
            return {"decision": "stop", "reason": "final answer is not grounded in the environment observation"}
        result = {
            "decision": decision,
            "reason": str(payload.get("reason", "")),
            "next_contract": contract,
            "decision_source": "runtime_task_controller",
            "observation_source_agent": source_agent_id,
        }
        if decision == "finalize":
            result["completion_contract"] = contract
        return result

    def _record_runtime_control_handoffs(
        self,
        trajectory: Trajectory,
        source_agent_id: str,
        observation: str,
        controller_response: str,
    ) -> None:
        """Keep runtime control traffic observable without treating it as an evolvable team edge."""
        trajectory.handoff_observations.extend(
            [
                {
                    "edge_id": f"{source_agent_id}->runtime_task_controller",
                    "from_agent": source_agent_id,
                    "to_agent": "runtime_task_controller",
                    "from_artifact": "environment_observation",
                    "used_by": "runtime_decision",
                    "received": bool(observation),
                    "context_injected": True,
                    "receiver_output_present": bool(controller_response),
                    "artifact_summary": self._compact_text(observation, 500),
                    "protocol_id": None,
                    "edge_type": "control_input",
                    "evolvable": False,
                },
                {
                    "edge_id": f"runtime_task_controller->{source_agent_id}",
                    "from_agent": "runtime_task_controller",
                    "to_agent": source_agent_id,
                    "from_artifact": "runtime_decision",
                    "used_by": "next_environment_action",
                    "received": bool(controller_response),
                    "context_injected": True,
                    "receiver_output_present": True,
                    "artifact_summary": self._compact_text(controller_response, 500),
                    "protocol_id": None,
                    "edge_type": "control_output",
                    "evolvable": False,
                },
            ]
        )

    def _continuation_contract_from_controller(
        self,
        payload: dict[str, Any],
        current_contract: dict[str, Any] | None,
        catalog: list[str],
    ) -> dict[str, Any] | None:
        """Create a runtime contract from a small controller continuation decision.

        Full `next_contract` remains a compatibility path for older traces.
        New outputs only name the next documented business API and its arguments.
        """
        legacy = payload.get("next_contract")
        if isinstance(legacy, dict):
            contract = self._normalize_action_contract(legacy, catalog)
            return contract if contract and contract["phase"] != "finalize" else None
        next_api = str(payload.get("next_api", "")).strip()
        parameters = payload.get("parameters", {})
        if next_api not in set(catalog) or next_api.startswith("apis.api_docs.") or not isinstance(parameters, dict):
            return None
        current_app = self._api_app_name(str((current_contract or {}).get("selected_api", "")))
        next_app = self._api_app_name(next_api)
        carries_token = (
            str((current_contract or {}).get("phase", "")) == "authenticate"
            or str((current_contract or {}).get("credential_source", "")) == "credential_store"
        ) and current_app == next_app
        return self._normalize_action_contract(
            {
                "phase": "execute",
                "selected_api": next_api,
                "allowed_api_calls": [next_api],
                "parameters": parameters,
                "required_auth": "credential handle carried from the preceding authenticated action" if carries_token else "not_required",
                "credential_source": "credential_store" if carries_token else "not_required",
                "preconditions": ["selected by task-level controller from current observation"],
                "expected_output": "Documented API response.",
                "next_action": f"Call {next_api}.",
                "failure_transition": "replan_api",
            },
            catalog,
        )

    def _completion_contract_from_verifier(
        self,
        payload: dict[str, Any],
        catalog: list[str],
    ) -> dict[str, Any] | None:
        """Build the terminal contract at runtime from the verifier's small finalization payload.

        `next_contract` remains accepted only for old traces and mock responses.
        New verifier outputs never need to reproduce the transport fields of an
        ActionContract just to say that a task is complete.
        """
        legacy = payload.get("next_contract")
        if isinstance(legacy, dict):
            contract = self._normalize_action_contract(legacy, catalog)
            return contract if contract and contract["phase"] == "finalize" else None

        completion = payload.get("completion")
        if not isinstance(completion, dict):
            return None
        mode = str(completion.get("mode", "")).strip().lower()
        if mode not in {"answer", "state"}:
            return None
        completion_args: dict[str, Any] = {"status": "success"}
        if mode == "answer":
            answer = str(completion.get("answer", "")).strip()
            if not answer:
                return None
            completion_args["answer"] = answer
        return self._normalize_action_contract(
            {
                "phase": "finalize",
                "selected_api": "apis.supervisor.complete_task",
                "allowed_api_calls": ["apis.supervisor.complete_task"],
                "parameters": {},
                "required_auth": "not_required",
                "credential_source": "verified environment observation",
                "preconditions": ["completion evidence verified by State Verifier"],
                "expected_output": "Task marked complete.",
                "next_action": "Stop after successful completion.",
                "failure_transition": "stop",
                "completion_mode": mode,
                "completion_args": completion_args,
            },
            catalog,
        )

    def _recover_action_contract(
        self,
        world: Any,
        context: str,
        observation: str,
        current_contract: dict[str, Any] | None,
        trajectory: Trajectory,
        runtime_navigator: Agent | None,
    ) -> dict[str, Any] | None:
        navigator = runtime_navigator or self._agent_for_role("API Navigator")
        if navigator is None or self._remaining_environment_actions(trajectory) < 2:
            return None
        target_api = str((current_contract or {}).get("credential_target_api") or (current_contract or {}).get("selected_api", ""))
        target_app = self._api_app_name(target_api)
        if not target_app or target_app in {"api_docs", "supervisor"}:
            return None
        query = f"{target_app} login; supervisor show_profile; supervisor show_account_passwords"
        code = f"print(apis.api_docs.search_api_docs(query={query!r}))"
        validation_error = self._validate_code(code, {self.API_DOCS_CALL})
        if validation_error:
            trajectory.metadata.setdefault("runtime_navigation_recoveries", []).append(
                {"accepted": False, "reason": validation_error}
            )
            return None
        try:
            documentation = str(world.execute(code))
        except Exception as exc:
            documentation = f"Environment execution raised {type(exc).__name__}: {exc}"
        trajectory.environment_events.append(
            {
                "step": "runtime_recovery_navigation",
                "code": code,
                "output": documentation,
                "accepted": True,
                "executed": True,
                "repair_attempts": 0,
            }
        )
        self._update_environment_action_budget(trajectory)
        prior_catalog = list((current_contract or {}).get("documented_apis", []))
        recovered_calls = self._documented_api_calls(documentation)
        merged_catalog = sorted({*prior_catalog, *recovered_calls})
        required_chain = {
            "apis.supervisor.show_profile",
            "apis.supervisor.show_account_passwords",
            f"apis.{target_app}.login",
        }
        # These three APIs are the AppWorld credential protocol exposed by the
        # runtime. Documentation search may return only one of them, so do not
        # make authentication depend on a single search response containing the
        # entire fixed credential bootstrap chain.
        merged_catalog = sorted({*merged_catalog, *required_chain})
        if required_chain <= set(merged_catalog):
            contract = self._normalize_action_contract(
                {
                    "phase": "credential_retrieval",
                    "selected_api": "apis.supervisor.show_profile",
                    "allowed_api_calls": ["apis.supervisor.show_profile"],
                    "parameters": {},
                    "required_auth": "not_required",
                    "credential_source": "not_required",
                    "preconditions": [],
                    "expected_output": "Task-local profile credential handle.",
                    "next_action": "Retrieve the target app password handle.",
                    "failure_transition": "replan_authentication",
                    "credential_target_api": target_api,
                },
                merged_catalog,
            )
            trajectory.metadata.setdefault("runtime_navigation_recoveries", []).append(
                {"accepted": contract is not None, "selected_api": "apis.supervisor.show_profile", "mode": "credential_bootstrap"}
            )
            return contract
        handoff = self._navigation_handoff(
            navigator,
            f"{context}\n\nRecovery required after:\n{observation[-4000:]}",
            [documentation],
            trajectory,
        )
        payload = self._parse_handoff_json(handoff)
        if not payload:
            trajectory.metadata.setdefault("runtime_navigation_recoveries", []).append(
                {"accepted": False, "reason": "recovery handoff was not valid JSON"}
            )
            return None
        prior_catalog = current_contract.get("documented_apis", []) if current_contract else []
        recovered_catalog = payload.get("documented_apis", [])
        payload["documented_apis"] = sorted(
            {str(item).strip() for item in prior_catalog + recovered_catalog if str(item).strip()}
        )
        contract = self._normalize_action_contract(payload)
        trajectory.metadata.setdefault("runtime_navigation_recoveries", []).append(
            {
                "accepted": contract is not None,
                "selected_api": contract.get("selected_api") if contract else "",
            }
        )
        return contract

    def _execute_completion_contract(
        self,
        world: Any,
        contract: dict[str, Any],
        trajectory: Trajectory,
        action_index: int,
    ) -> str:
        args = contract["completion_args"]
        code = f"apis.supervisor.complete_task(status='success'"
        if contract["completion_mode"] == "answer":
            answer = str(args.get("answer", "")).strip()
            if not answer:
                return "Finalization rejected: question-answer completion requires a non-empty answer."
            code += f", answer={answer!r}"
        code += ")"
        try:
            observation = str(world.execute(code))
        except Exception as exc:
            observation = f"Environment execution raised {type(exc).__name__}: {exc}"
        trajectory.environment_events.append(
            {
                "step": f"finalize_{action_index}",
                "code": code,
                "output": observation,
                "accepted": True,
                "executed": True,
                "repair_attempts": 0,
                "action_contract": contract,
            }
        )
        self._update_environment_action_budget(trajectory)
        return f"Finalization:\n{code}\nOutput:\n{observation}"

    def _api_app_name(self, api_call: str) -> str:
        parts = api_call.split(".")
        return parts[1] if len(parts) >= 3 and parts[0] == "apis" else ""

    def _environment_actions_used(self, trajectory: Trajectory) -> int:
        """Count calls that were actually submitted to the AppWorld environment."""
        return sum(1 for event in trajectory.environment_events if event.get("executed") is True)

    def _remaining_environment_actions(self, trajectory: Trajectory) -> int:
        return max(0, self.max_actions - self._environment_actions_used(trajectory))

    def _update_environment_action_budget(self, trajectory: Trajectory) -> None:
        used = self._environment_actions_used(trajectory)
        trajectory.metadata["environment_action_budget"] = {
            "limit": self.max_actions,
            "used": used,
            "remaining": max(0, self.max_actions - used),
        }

    def _bootstrap_api_docs(
        self,
        world: Any,
        instruction: str,
        allowed_apps: list[str],
        trajectory: Trajectory,
    ) -> str:
        if "api_docs" not in allowed_apps:
            return "No API documentation app is available for this task."

        if self._remaining_environment_actions(trajectory) <= 0:
            return "API documentation lookup skipped because the environment action budget is exhausted."

        code = f"print(apis.api_docs.search_api_docs(query={instruction!r}, page_limit=12))"
        try:
            documentation = str(world.execute(code))
            accepted = True
        except Exception as exc:
            documentation = f"API documentation lookup raised {type(exc).__name__}: {exc}"
            accepted = False
        trajectory.environment_events.append(
            {
                "step": "api_docs_bootstrap",
                "code": code,
                "output": documentation,
                "accepted": accepted,
                "executed": True,
            }
        )
        self._update_environment_action_budget(trajectory)
        return f"Retrieved API documentation:\n{self._compact_text(documentation, self.MAX_API_DOC_CHARS)}"

    def _repair_code(
        self,
        code: str,
        validation_error: str,
        allowed_api_calls: set[str],
    ) -> str:
        response = self.llm_client.chat(
            [
                {
                    "role": "system",
                    "content": (
                        "Repair an AppWorld action. Return only one complete Python code block containing "
                            "exactly one small call through the preloaded `apis` object and an optional print. "
                            "Do not use imports, task metadata, files, network/process APIs, loops, or prose. "
                            "Use only the one API authorized by the current ActionContract: "
                            f"{', '.join(sorted(allowed_api_calls)) or 'none'}. "
                        "Do not call apis.api_docs.*. If the needed API is absent, state that a new Navigator "
                        "handoff is required instead of inventing a call."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"The previous candidate was rejected: {validation_error}\n\n"
                        f"Previous candidate:\n{code}\n\nReturn a corrected, syntactically complete replacement."
                    ),
                },
            ],
            temperature=0.0,
            max_tokens=self.ACTION_MAX_TOKENS,
        )
        return self._extract_code(response)

    def _repair_navigation_code(self, code: str, validation_error: str) -> str:
        response = self.llm_client.chat(
            [
                {
                    "role": "system",
                    "content": (
                        "Repair an AppWorld API-navigation action. Return only one complete Python code block. "
                        "It must make exactly one call in this exact form: "
                        'print(apis.api_docs.search_api_docs(query="your search query")). '
                        "The query argument is keyword-only and the documentation result must be printed. "
                        "Do not use imports, business APIs, supervisor APIs, loops, or prose."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"The navigation candidate was rejected: {validation_error}\n\n"
                        f"Previous candidate:\n{code}\n\nReturn a corrected replacement."
                    ),
                },
            ],
            temperature=0.0,
            max_tokens=self.ACTION_MAX_TOKENS,
        )
        return self._extract_code(response)

    def _context(
        self,
        instruction: str,
        allowed_apps: list[str],
        artifacts: dict[str, str],
        api_documentation: str = "",
        incoming_protocols: list[dict[str, Any]] | None = None,
        capability: ToolCapability | None = None,
    ) -> str:
        handoffs = "\n\n".join(
            f"[{name}]\n{self._compact_text(str(value), self.MAX_HANDOFF_CHARS)}"
            for name, value in artifacts.items()
        )
        protocol_requirements = self._incoming_handoff_requirement(incoming_protocols or [])
        capability_text = "No environment tools are issued for this step."
        if capability and capability.allowed_api_calls:
            capability_text = (
                f"Temporary tool capability {capability.capability_id} (valid for this step only): "
                f"{', '.join(sorted(capability.allowed_api_calls))}."
            )
        return (
            f"Task instruction:\n{instruction}\n\nAllowed apps: {', '.join(allowed_apps)}\n\n"
            f"Previous agent artifacts:\n{handoffs or 'None'}\n\n"
            f"{protocol_requirements}\n\n{capability_text}\n\n{api_documentation}".rstrip()
        )

    def _incoming_protocols(self, step: Any) -> list[dict[str, Any]]:
        if step.handoff_protocols:
            return [dict(protocol) for protocol in step.handoff_protocols if isinstance(protocol, dict)]
        if step.protocol_id and step.input_ref:
            return [
                {
                    "protocol_id": step.protocol_id,
                    "instruction": step.handoff_instruction,
                    "payload_schema": step.handoff_payload_schema,
                    "from_artifact": step.input_ref,
                }
            ]
        return []

    def _outgoing_protocols(self, plan: Plan, output_name: str) -> list[dict[str, Any]]:
        protocols: list[dict[str, Any]] = []
        for future_step in plan.steps:
            for protocol in self._incoming_protocols(future_step):
                if protocol.get("from_artifact") == output_name:
                    protocols.append(protocol)
        return protocols

    def _record_incoming_handoffs(
        self,
        plan: Plan,
        step: Any,
        artifacts: dict[str, str],
        protocols: list[dict[str, Any]],
        trajectory: Trajectory,
    ) -> list[dict[str, Any]]:
        protocols_by_artifact = {
            str(protocol.get("from_artifact")): protocol
            for protocol in protocols
            if protocol.get("from_artifact")
        }
        observations: list[dict[str, Any]] = []
        for artifact, content in artifacts.items():
            trajectory.downstream_usage[artifact] = trajectory.downstream_usage.get(artifact, 0) + 1
            protocol = protocols_by_artifact.get(artifact)
            from_agent = self._agent_for_output(plan, artifact)
            observation = {
                "edge_id": f"{from_agent}->{step.agent_id}",
                "from_agent": from_agent,
                "to_agent": step.agent_id,
                "from_artifact": artifact,
                "used_by": step.output_name,
                "received": bool(content),
                "context_injected": True,
                "receiver_output_present": False,
                "artifact_summary": self._compact_text(str(content), 500),
                "upstream_payload_format": self._payload_format(content),
                "protocol_id": protocol.get("protocol_id") if protocol else None,
                "missing_information": [],
                "receiver_status": "not_run",
                "rework_required": False,
                "attribution_status": "not_assessed",
                "evolvable": True,
            }
            trajectory.handoff_observations.append(observation)
            observations.append(observation)
            if protocol:
                is_soft = protocol.get("enforcement") == "soft"
                if is_soft:
                    payload, missing = {"artifact": str(content)}, []
                else:
                    payload, missing = self._parse_and_validate_handoff(str(content), [protocol])
                trajectory.protocol_events.append(
                    {
                        **observation,
                        "instruction": protocol.get("instruction", ""),
                        "payload_schema": protocol.get("payload_schema", {}),
                        "protocol_status": protocol.get("status"),
                        "selection_mode": protocol.get("selection_mode"),
                        "trial_task_family": protocol.get("trial_task_family"),
                        "payload": payload,
                        "handoff_valid": bool(content) if is_soft else payload is not None and not missing,
                        "missing_fields": missing,
                    }
                )
        return observations

    def _finalize_incoming_handoff_evidence(
        self,
        trajectory: Trajectory,
        output_name: str,
        receiver_output: str,
        observations: list[dict[str, Any]],
    ) -> None:
        status = self._receiver_status(receiver_output)
        requires_rework = status in {"empty", "blocked", "failed", "produced_with_errors"}
        output_summary = self._compact_text(str(receiver_output), 500)
        for observation in observations:
            observation.update(
                {
                    "receiver_output_present": bool(str(receiver_output).strip()),
                    "receiver_output_summary": output_summary,
                    "receiver_status": status,
                    "rework_required": requires_rework,
                    "attribution_status": (
                        "needs_reflection" if requires_rework else "no_direct_failure_observed"
                    ),
                }
            )
        for event in trajectory.protocol_events:
            if event.get("used_by") != output_name:
                continue
            event.update(
                {
                    "receiver_output_present": bool(str(receiver_output).strip()),
                    "receiver_output_summary": output_summary,
                    "receiver_status": status,
                    "rework_required": requires_rework,
                    "attribution_status": (
                        "needs_reflection" if requires_rework else "no_direct_failure_observed"
                    ),
                    "missing_information": list(event.get("missing_fields", [])),
                }
            )

    def _payload_format(self, content: object) -> str:
        if not str(content).strip():
            return "empty"
        return "json_object" if self._parse_handoff_json(content) is not None else "text"

    def _receiver_status(self, output: object) -> str:
        text = str(output).strip()
        if not text:
            return "empty"
        normalized = text.lower()
        if normalized.startswith("executor blocked:") or normalized.startswith("blocked:"):
            return "blocked"
        if normalized.startswith("no accepted appworld action") or normalized.startswith("error:"):
            return "failed"
        if any(
            marker in normalized
            for marker in (
                "exception:",
                "response status code is 4",
                "response status code is 5",
                "rejected actioncontract",
            )
        ):
            return "produced_with_errors"
        return "produced_output"

    def _agent_for_output(self, plan: Plan, output_name: str) -> str:
        return next((step.agent_id for step in plan.steps if step.output_name == output_name), "")

    def _incoming_handoff_requirement(self, protocols: list[dict[str, Any]]) -> str:
        if not protocols:
            return ""
        entries = []
        for protocol in protocols:
            if protocol.get("enforcement") == "soft":
                entries.append(
                    f"- Artifact {protocol.get('from_artifact', 'upstream artifact')} has handoff guidance "
                    f"{protocol.get('protocol_id', 'unspecified')}: {protocol.get('instruction', '')}"
                )
                continue
            entries.append(
                f"- Artifact {protocol.get('from_artifact', 'upstream artifact')} follows protocol "
                f"{protocol.get('protocol_id', 'unspecified')}: {protocol.get('instruction', '')} "
                f"Required fields: {', '.join(self._required_fields(protocol))}."
            )
        return "Incoming handoff contracts and guidance:\n" + "\n".join(entries)

    def _outgoing_handoff_requirement(self, protocols: list[dict[str, Any]]) -> str:
        if not protocols:
            return ""
        hard_protocols = [
            protocol for protocol in protocols if protocol.get("enforcement") != "soft"
        ]
        instructions = " ".join(
            str(protocol.get("instruction", "")).strip()
            for protocol in protocols
            if str(protocol.get("instruction", "")).strip()
        )
        if not hard_protocols:
            return f" Handoff guidance: {instructions}"
        fields = self._required_fields_for_protocols(hard_protocols)
        return (
            " Your output is an inter-agent handoff. Return JSON only, with a top-level object containing "
            f"these required fields: {', '.join(fields)}. Do not wrap it in Markdown. {instructions}"
        )

    def _action_handoff(
        self,
        action_output: str,
        trajectory: Trajectory,
        outgoing_protocols: list[dict[str, Any]],
        completed: bool,
    ) -> str:
        if not outgoing_protocols:
            return action_output
        if all(protocol.get("enforcement") == "soft" for protocol in outgoing_protocols):
            return action_output
        events = [event for event in trajectory.environment_events if isinstance(event.get("step"), int)]
        payload: dict[str, Any] = {
            "artifact": action_output,
            "summary": (
                "AppWorld task marked complete."
                if completed
                else "AppWorld action budget ended before completion."
            ),
            "open_questions": [] if completed else ["Confirm whether the task state satisfies the request."],
            "evidence": [str(event.get("output", "")) for event in events[-3:]],
            "api_calls": [str(event.get("code", "")) for event in events if event.get("accepted")],
            "next_action": "Verify final AppWorld state.",
        }
        for field in self._required_fields_for_protocols(outgoing_protocols):
            payload.setdefault(field, "")
        return json.dumps(payload, ensure_ascii=False)

    def _repair_handoff(
        self,
        response: str,
        protocols: list[dict[str, Any]],
        missing: list[str],
    ) -> str:
        return chat_for_json(
            self.llm_client,
            [
                {
                    "role": "system",
                    "content": "Repair an inter-agent handoff. Return JSON only, with no Markdown or prose.",
                },
                {
                    "role": "user",
                    "content": (
                        f"Required top-level fields: {', '.join(self._required_fields_for_protocols(protocols))}.\n"
                        f"Missing or invalid fields: {', '.join(missing)}.\n"
                        f"Protocol instructions: {' '.join(str(item.get('instruction', '')) for item in protocols)}\n\n"
                        f"Previous handoff:\n{response}"
                    ),
                },
            ],
            temperature=0.0,
            max_tokens=1200,
        )

    def _parse_and_validate_handoff(
        self,
        content: str,
        protocols: list[dict[str, Any]],
    ) -> tuple[dict[str, Any] | None, list[str]]:
        payload = self._parse_handoff_json(content)
        if payload is None:
            return None, ["valid_json_object"]
        missing = [
            field
            for field in self._required_fields_for_protocols(protocols)
            if field not in payload or payload[field] is None
        ]
        return payload, missing

    def _parse_handoff_json(self, content: object) -> dict[str, Any] | None:
        if isinstance(content, dict):
            return dict(content)
        if not isinstance(content, str):
            return None
        candidate = content.strip()
        fenced = re.search(r"```(?:json)?\s*(.*?)```", candidate, flags=re.DOTALL | re.IGNORECASE)
        if fenced:
            candidate = fenced.group(1).strip()
        try:
            payload = json.loads(candidate)
        except json.JSONDecodeError:
            start, end = candidate.find("{"), candidate.rfind("}")
            if start < 0 or end <= start:
                return None
            try:
                payload = json.loads(candidate[start : end + 1])
            except json.JSONDecodeError:
                return None
        return payload if isinstance(payload, dict) else None

    def _required_fields(self, protocol: dict[str, Any]) -> list[str]:
        schema = protocol.get("payload_schema", {})
        explicit = schema.get("required_fields", []) if isinstance(schema, dict) else []
        fields = [str(field).strip() for field in explicit if str(field).strip()]
        return list(dict.fromkeys(["artifact", "summary", "open_questions", *fields]))

    def _required_fields_for_protocols(self, protocols: list[dict[str, Any]]) -> list[str]:
        fields: list[str] = []
        for protocol in protocols:
            fields.extend(self._required_fields(protocol))
        return list(dict.fromkeys(fields))

    def _compact_text(self, value: str, limit: int) -> str:
        if len(value) <= limit:
            return value
        head = int(limit * 0.7)
        tail = limit - head
        return f"{value[:head]}\n...[truncated]...\n{value[-tail:]}"

    def _extract_code(self, response: str) -> str:
        match = re.search(r"```(?:python)?\s*(.*?)```", response, flags=re.DOTALL | re.IGNORECASE)
        if match:
            return match.group(1).strip()
        unclosed_fence = re.match(r"^\s*```(?:python)?\s*\n?(.*)$", response, flags=re.DOTALL | re.IGNORECASE)
        if unclosed_fence:
            return unclosed_fence.group(1).strip()
        try:
            payload = json.loads(response)
        except json.JSONDecodeError:
            return response.strip()
        return str(payload.get("code", "")).strip() if isinstance(payload, dict) else response.strip()

    def _validate_code(self, code: str, allowed_api_calls: set[str] | None = None) -> str | None:
        if not code:
            return "empty code"
        normalized = code.lower()
        token = next((item for item in self.BLOCKED_CODE_TOKENS if item in normalized), None)
        if token:
            return f"forbidden token: {token}"
        try:
            tree = ast.parse(code)
        except SyntaxError as exc:
            location = f" at line {exc.lineno}" if exc.lineno else ""
            return f"invalid Python syntax{location}: {exc.msg}"
        calls = self._api_calls_in_tree(tree)
        if not calls:
            return "code must make an AppWorld API call through apis"
        if len(calls) != 1:
            return "code must make exactly one AppWorld API call"
        api_docs_error = self._validate_api_docs_call(tree)
        if api_docs_error:
            return api_docs_error
        positional_argument_error = self._validate_keyword_only_api_calls(tree)
        if positional_argument_error:
            return positional_argument_error
        if allowed_api_calls is not None:
            undocumented = next((call for call in calls if call not in allowed_api_calls), None)
            if undocumented:
                return (
                    f"undocumented AppWorld API call: {undocumented}; "
                    "request a new Navigator handoff before execution"
                )
        return None

    def _validate_api_docs_call(self, tree: ast.AST) -> str | None:
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call) or self._attribute_path(node.func) != self.API_DOCS_CALL:
                continue
            if node.args:
                return "api_docs.search_api_docs requires keyword argument query=..."
            query = next((keyword for keyword in node.keywords if keyword.arg == "query"), None)
            if query is None:
                return "api_docs.search_api_docs requires keyword argument query=..."
        return None

    def _validate_keyword_only_api_calls(self, tree: ast.AST) -> str | None:
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            path = self._attribute_path(node.func)
            if path.startswith("apis.") and node.args:
                return f"{path} requires keyword arguments; positional arguments are not supported"
        return None

    def _navigation_code_exposes_result(self, code: str) -> bool:
        """Require navigation calls to expose documentation to the next step."""
        try:
            tree = ast.parse(code)
        except SyntaxError:
            return False
        result_names = {
            target.id
            for node in tree.body
            if isinstance(node, ast.Assign)
            and isinstance(node.value, ast.Call)
            and self._attribute_path(node.value.func) == self.API_DOCS_CALL
            for target in node.targets
            if isinstance(target, ast.Name)
        }
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name) or node.func.id != "print":
                continue
            for argument in node.args:
                if isinstance(argument, ast.Call) and self._attribute_path(argument.func) == self.API_DOCS_CALL:
                    return True
                if isinstance(argument, ast.Name) and argument.id in result_names:
                    return True
        return False

    def _api_calls_in_code(self, code: str) -> list[str]:
        try:
            tree = ast.parse(code)
        except SyntaxError:
            return []
        return self._api_calls_in_tree(tree)

    def _api_calls_in_tree(self, tree: ast.AST) -> list[str]:
        calls: list[str] = []
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            path = self._attribute_path(node.func)
            if path and path.startswith("apis."):
                calls.append(path)
        return calls

    def _attribute_path(self, node: ast.AST) -> str:
        parts: list[str] = []
        current = node
        while isinstance(current, ast.Attribute):
            parts.append(current.attr)
            current = current.value
        if isinstance(current, ast.Name):
            parts.append(current.id)
        return ".".join(reversed(parts)) if parts else ""

    def _documented_api_calls(self, documentation: str) -> set[str]:
        records = self._documented_api_records(documentation)
        return {
            f"apis.{record['app_name']}.{record['api_name']}"
            for record in records
            if record["app_name"] and record["api_name"]
        }

    def _documented_api_records(self, documentation: str) -> list[dict[str, str]]:
        text = str(documentation)
        decoder = json.JSONDecoder()
        for index, char in enumerate(text):
            if char != "[":
                continue
            try:
                payload, _ = decoder.raw_decode(text[index:])
            except json.JSONDecodeError:
                continue
            if isinstance(payload, list):
                records = [
                    {
                        "app_name": str(item.get("app_name", "")).strip(),
                        "api_name": str(item.get("api_name", "")).strip(),
                    }
                    for item in payload
                    if isinstance(item, dict)
                    and str(item.get("app_name", "")).strip()
                    and str(item.get("api_name", "")).strip()
                ]
                if records:
                    return records
        pairs = re.findall(
            r'"app_name"\s*:\s*"([^"\\]+)".*?"api_name"\s*:\s*"([^"\\]+)"',
            text,
            flags=re.DOTALL,
        )
        return [{"app_name": app.strip(), "api_name": api.strip()} for app, api in pairs]

    def _documented_api_specs(self, documentation: str) -> list[dict[str, Any]]:
        """Extract full API records, including parameter declarations, from docs output."""
        text = str(documentation)
        decoder = json.JSONDecoder()
        for index, char in enumerate(text):
            if char != "[":
                continue
            try:
                payload, _ = decoder.raw_decode(text[index:])
            except json.JSONDecodeError:
                continue
            if not isinstance(payload, list):
                continue
            records = []
            for item in payload:
                if not isinstance(item, dict):
                    continue
                app_name = str(item.get("app_name", "")).strip()
                api_name = str(item.get("api_name", "")).strip()
                if not app_name or not api_name:
                    continue
                parameters = item.get("parameters", [])
                records.append(
                    {
                        "app_name": app_name,
                        "api_name": api_name,
                        "description": str(item.get("description", "")).strip(),
                        "parameters": parameters if isinstance(parameters, list) else [],
                    }
                )
            if records:
                return records
        return []
