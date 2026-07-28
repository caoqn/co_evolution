from __future__ import annotations

from contextlib import contextmanager
import json
from pathlib import Path
import re
import sys
from typing import Any, Callable, Iterator

from co_evolution import CoEvolutionPipeline
from co_evolution.evaluation.evaluator import Evaluator
from co_evolution.execution.appworld_executor import AppWorldRolloutExecutor
from co_evolution.llm.client import LLMClient, build_llm_client, chat_for_json
from co_evolution.planning.decomposer import TaskDecomposer
from co_evolution.schemas import Agent, CollaborationMemory, Evaluation, Skill, Subtask, TaskSpec, Trajectory
from co_evolution.storage.bank_store import BankStore
from co_evolution.storage.jsonl_store import JsonlStore
from co_evolution.storage.task_commit_store import TaskCommitStore


class AppWorldUnavailableError(RuntimeError):
    pass


class AppWorldAdapter:
    """Small wrapper around the official AppWorld Python API."""

    def __init__(
        self,
        root: str | Path | None = None,
        world_factory: Callable[..., Any] | None = None,
        task_loader: Callable[[str], list[str]] | None = None,
    ) -> None:
        self.root = Path(root).expanduser() if root else None
        self.world_factory = world_factory
        self.task_loader = task_loader

    def load_task_ids(self, split: str, limit: int | None = None) -> list[str]:
        if self.task_loader:
            task_ids = self.task_loader(split)
        else:
            appworld = self._import_appworld()
            self._update_root(appworld)
            task_ids = appworld.load_task_ids(split)
        return list(task_ids[:limit] if limit is not None else task_ids)

    @contextmanager
    def task_world(
        self,
        task_id: str,
        experiment_name: str,
        max_actions: int,
    ) -> Iterator[Any]:
        if self.world_factory:
            world = self.world_factory(task_id=task_id, experiment_name=experiment_name, max_interactions=max_actions)
        else:
            appworld = self._import_appworld()
            self._update_root(appworld)
            world = appworld.AppWorld(
                task_id=task_id,
                experiment_name=experiment_name,
                max_interactions=max_actions,
                raise_on_unsafe_syntax=True,
                null_patch_unsafe_execution=True,
                load_ground_truth=True,
            )
        try:
            yield world
        finally:
            world.close()

    def task_prompt(self, world: Any, task_id: str) -> str:
        instruction = str(world.task.instruction)
        allowed_apps = ", ".join(getattr(world.task, "allowed_apps", []))
        return f"Task ID: {task_id}\nAppWorld instruction:\n{instruction}\nAllowed apps: {allowed_apps}"

    def evaluate(self, world: Any, trajectory: Trajectory) -> Evaluation:
        with self._task_evaluation_import_scope():
            report = world.evaluate().to_dict()
        success = bool(report.get("success", False))
        passed = report.get("pass_count")
        if not isinstance(passed, int):
            pass_records = report.get("passes")
            passed = len(pass_records) if isinstance(pass_records, list) else None
        total = report.get("num_tests")
        if isinstance(passed, int) and isinstance(total, int) and total > 0:
            score = passed / total
        else:
            score = 1.0 if success else 0.0
        failures = [] if success else ["appworld_state_evaluation_failed"]
        failures.extend(trajectory.failures)
        return Evaluation(
            task_id=trajectory.task_id,
            task_score=score,
            subtask_scores={call.subtask_id: score for call in trajectory.skill_calls},
            failure_analysis=failures,
            feedback_available=True,
            feedback_source="appworld_state_evaluator",
            metadata={"appworld_report": report, "passed_test_count": passed, "total_test_count": total},
        )

    @contextmanager
    def _task_evaluation_import_scope(self) -> Iterator[None]:
        """Prevent this project's ``evaluation`` package from shadowing a task evaluator."""
        project_package_dir = Path(__file__).resolve().parents[1]
        original_path = list(sys.path)
        previous_module = sys.modules.pop("evaluation", None)
        sys.path[:] = [
            entry
            for entry in sys.path
            if Path(entry or ".").resolve() != project_package_dir
        ]
        try:
            yield
        finally:
            sys.modules.pop("evaluation", None)
            if previous_module is not None:
                sys.modules["evaluation"] = previous_module
            sys.path[:] = original_path

    def _import_appworld(self) -> Any:
        try:
            import appworld
        except ModuleNotFoundError as exc:
            raise AppWorldUnavailableError(
                "AppWorld is not installed. Run: pip install appworld && appworld install && appworld download data"
            ) from exc
        return appworld

    def _update_root(self, appworld: Any) -> None:
        if self.root:
            appworld.update_root(str(self.root))


class AppWorldTaskDecomposer(TaskDecomposer):
    """LLM-first AppWorld decomposition with a safe state-mutation fallback."""

    APPWORLD_ROLES = {
        "Task Planner",
        "API Navigator",
        "App Executor",
        "State Verifier",
    }
    APP_NAMES = {
        "amazon",
        "file_system",
        "gmail",
        "phone",
        "simple_note",
        "splitwise",
        "spotify",
        "todoist",
        "venmo",
    }
    ROLE_FUNCTIONS = {
        "Task Planner": "appworld_planning",
        "API Navigator": "appworld_api_navigation",
        "App Executor": "appworld_api_execution",
        "State Verifier": "appworld_state_verification",
    }

    def decompose(self, raw_task: str) -> TaskSpec:
        task_id = self._extract_task_id(raw_task)
        if self.llm_client:
            task_spec = self._decompose_appworld_with_llm(raw_task)
            if task_spec:
                task_spec.task_id = task_id
                task_spec.metadata["decomposition_source"] = "appworld_llm"
                self._add_task_context(task_spec)
                return task_spec
        task_spec = self._fallback_decompose(raw_task, task_id)
        self._add_task_context(task_spec)
        return task_spec

    def _add_task_context(self, task_spec: TaskSpec) -> None:
        instruction = self._extract_instruction(task_spec.raw_task).lower()
        allowed_apps = {
            item.strip().lower()
            for item in self._extract_line(task_spec.raw_task, "Allowed apps").split(",")
            if item.strip().lower() in self.APP_NAMES
        }
        task_spec.metadata["relevant_apps"] = sorted(
            allowed_apps
            or {
                app
                for app in self.APP_NAMES
                if app in instruction or app.replace("_", " ") in instruction
            }
        )
        mutation_terms = {
            "add",
            "create",
            "delete",
            "follow",
            "like",
            "mark",
            "move",
            "pay",
            "rate",
            "rating",
            "remove",
            "rename",
            "reply",
            "save",
            "send",
            "set",
            "transfer",
            "unfollow",
            "update",
            "write",
        }
        words = set(re.findall(r"[a-z_]+", instruction))
        task_spec.metadata["operation_type"] = (
            "mutation" if mutation_terms & words else "query"
        )
        entity_terms = {"corresponding", "matching", "same", "related", "associated"}
        aggregation_terms = {"average", "count", "highest", "lowest", "most", "least", "sum", "total"}
        pagination_terms = {"all", "each", "every", "paginate", "pagination"}
        app_count = len(task_spec.metadata["relevant_apps"])
        task_spec.metadata["app_count"] = app_count
        task_spec.metadata["requires_entity_resolution"] = bool(
            app_count > 1 or entity_terms & words
        )
        task_spec.metadata["requires_aggregation"] = bool(aggregation_terms & words)
        task_spec.metadata["requires_pagination"] = bool(pagination_terms & words)
        if app_count > 1:
            workflow_type = "cross_app_transfer"
        elif task_spec.metadata["requires_aggregation"] or task_spec.metadata["requires_pagination"]:
            workflow_type = "batch_aggregation"
        else:
            workflow_type = f"single_app_{task_spec.metadata['operation_type']}"
        task_spec.metadata["workflow_type"] = workflow_type

    def _extract_instruction(self, raw_task: str) -> str:
        marker = "AppWorld instruction:\n"
        content = raw_task.split(marker, 1)[1] if marker in raw_task else raw_task
        return content.split("\nAllowed apps:", 1)[0].strip()

    def _decompose_appworld_with_llm(self, raw_task: str) -> TaskSpec | None:
        allowed_apps = self._extract_line(raw_task, "Allowed apps")
        prompt = {
            "appworld_task": raw_task,
            "allowed_apps": [item.strip() for item in allowed_apps.split(",") if item.strip()],
            "available_roles": sorted(self.APPWORLD_ROLES & set(self.available_roles or self.APPWORLD_ROLES)),
            "instruction": (
                "Return JSON only: {subtasks:[{id,description,required_role,required_functions,dependencies}]}. "
                "Create a task-specific, high-level collaboration DAG. Decompose independent information "
                "gathering work when useful, but do not plan individual API calls: the App Executor handles "
                "closed-loop actions from environment observations. Use only Task Planner, API Navigator, "
                "App Executor, and State Verifier. Include exactly one App Executor subtask; it is the only "
                "role allowed to mutate AppWorld state. Include at least one Task Planner, one API Navigator, "
                "and one State Verifier so team assignment and information flow remain explicit. "
                "API Navigator and State Verifier must not mutate state. "
                "The executor must depend on all required planning/navigation subtasks, and verification must "
                "depend on the executor. Dependencies must form a DAG."
            ),
        }
        try:
            response = chat_for_json(
                self.llm_client,
                [
                    {"role": "system", "content": "You are an AppWorld multi-agent task architect."},
                    {"role": "user", "content": json.dumps(prompt, ensure_ascii=False)},
                ],
                temperature=0.1,
                max_tokens=1600,
            )
            task_spec = self._task_spec_from_payload(raw_task, self._extract_json(response))
        except Exception:
            return None
        if not task_spec or not self._is_safe_appworld_dag(task_spec):
            return None
        self._canonicalize_required_functions(task_spec)
        return task_spec

    def _canonicalize_required_functions(self, task_spec: TaskSpec) -> None:
        original = {
            subtask.id: list(subtask.required_functions) for subtask in task_spec.subtasks
        }
        for subtask in task_spec.subtasks:
            subtask.required_functions = [self.ROLE_FUNCTIONS[subtask.required_role]]
        task_spec.required_functions = sorted(
            {function for subtask in task_spec.subtasks for function in subtask.required_functions}
        )
        task_spec.metadata["llm_required_functions"] = original
        task_spec.metadata["required_function_source"] = "appworld_role_contract"

    def _is_safe_appworld_dag(self, task_spec: TaskSpec) -> bool:
        if any(item.required_role not in self.APPWORLD_ROLES for item in task_spec.subtasks):
            return False
        executors = [item for item in task_spec.subtasks if item.required_role == "App Executor"]
        verifiers = [item for item in task_spec.subtasks if item.required_role == "State Verifier"]
        planners = [item for item in task_spec.subtasks if item.required_role == "Task Planner"]
        navigators = [item for item in task_spec.subtasks if item.required_role == "API Navigator"]
        if len(executors) != 1 or not verifiers or not planners or not navigators:
            return False
        executor = executors[0]
        if not executor.dependencies:
            return False
        executor_ids = {executor.id}
        return all(executor_ids <= set(item.dependencies) for item in verifiers)

    def _fallback_decompose(self, raw_task: str, task_id: str) -> TaskSpec:
        subtasks = [
            Subtask("plan", "Identify goals, constraints, and required AppWorld apps.", "Task Planner", ["appworld_planning"]),
            Subtask("navigate", "Prepare API-level information needed for the task.", "API Navigator", ["appworld_api_navigation"], ["plan"]),
            Subtask("execute", "Execute safe AppWorld API calls until the goal is complete.", "App Executor", ["appworld_api_execution"], ["plan", "navigate"]),
            Subtask("verify", "Summarize completion evidence and remaining uncertainty.", "State Verifier", ["appworld_state_verification"], ["execute"]),
        ]
        return TaskSpec(
            task_id=task_id,
            raw_task=raw_task,
            subtasks=subtasks,
            required_roles=[item.required_role for item in subtasks],
            required_functions=sorted({function for item in subtasks for function in item.required_functions}),
            metadata={"decomposition_source": "appworld_safe_template"},
        )

    def _extract_task_id(self, raw_task: str) -> str:
        prefix = "Task ID:"
        return raw_task.split("\n", 1)[0].removeprefix(prefix).strip() or "appworld_unknown_task"

    def _extract_line(self, raw_task: str, key: str) -> str:
        prefix = f"{key}:"
        for line in raw_task.splitlines():
            if line.startswith(prefix):
                return line.removeprefix(prefix).strip()
        return ""


class AppWorldExperimentRunner:
    def __init__(
        self,
        *,
        appworld_root: str | Path | None = None,
        bank_dir: str | Path = "runs/appworld/banks",
        output_dir: str | Path = "runs/appworld",
        experiment_name: str = "co_evolution_appworld",
        real_llm: bool = True,
        llm_provider: str = "config",
        llm_client: LLMClient | None = None,
        max_actions: int = 12,
        adapter: AppWorldAdapter | None = None,
    ) -> None:
        self.bank_store = BankStore(bank_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.task_commits = TaskCommitStore(self.output_dir / "task_commits")
        self.experiment_name = experiment_name
        self.real_llm = real_llm
        self.llm_provider = llm_provider
        self.llm_client = llm_client
        self.max_actions = max_actions
        self.adapter = adapter or AppWorldAdapter(appworld_root)

    def train(self, task_ids: list[str] | None = None, limit: int | None = None) -> dict[str, float]:
        return self._run_split("train", task_ids, limit, update=True, use_team_templates=True)

    def evaluate(
        self,
        split: str = "dev",
        task_ids: list[str] | None = None,
        limit: int | None = None,
        use_team_templates: bool = True,
    ) -> dict[str, float]:
        if split not in {"dev", "test_normal", "test_challenge"}:
            raise ValueError("Evaluation must use dev, test_normal, or test_challenge with frozen banks.")
        return self._run_split(split, task_ids, limit, update=False, use_team_templates=use_team_templates)

    def compare_team_templates(
        self,
        task_ids: list[str] | None = None,
        limit: int | None = None,
        split: str = "dev",
    ) -> dict[str, float]:
        if split != "dev":
            raise ValueError("Run paired template comparisons on dev only; keep test splits for final reporting.")
        selected = task_ids[:limit] if task_ids is not None else self.adapter.load_task_ids(split, limit)
        pipeline = self.build_pipeline()
        rows: list[dict[str, Any]] = []
        for task_id in selected:
            templated = self._run_one(pipeline, task_id, update=False, use_team_templates=True, run_label="template")
            fallback = self._run_one(pipeline, task_id, update=False, use_team_templates=False, run_label="fallback")
            template_score = float(templated["evaluation"].task_score)
            fallback_score = float(fallback["evaluation"].task_score)
            rows.append(
                {
                    "split": split,
                    "task_id": task_id,
                    "template_score": template_score,
                    "fallback_score": fallback_score,
                    "score_delta": template_score - fallback_score,
                    "template_win": template_score > fallback_score,
                    "template_assignment": templated["assignment_metadata"],
                    "fallback_assignment": fallback["assignment_metadata"],
                }
            )
        self._write_rows("dev_team_template_ab.jsonl", rows)
        return self._paired_summary(rows)

    def build_pipeline(self) -> CoEvolutionPipeline:
        llm_client = self.llm_client or (build_llm_client(provider=self.llm_provider) if self.real_llm else None)
        if llm_client is None:
            raise ValueError("AppWorld rollouts require a real LLM client or an injected test client.")
        pipeline = CoEvolutionPipeline(
            agents=self.build_agents(),
            seed_skills=self.build_seed_skills(),
            output_dir=self.output_dir / "trajectories",
            decomposer=AppWorldTaskDecomposer(llm_client=llm_client),
            llm_client=llm_client,
        )
        if self.bank_store.exists():
            self.bank_store.load(
                private_bank=pipeline.private_bank,
                shared_bank=pipeline.shared_bank,
                failure_bank=pipeline.failure_bank,
                collaboration_updater=pipeline.collaboration_updater,
            )
        self._bootstrap_team_templates(pipeline)
        self._bootstrap_seed_handoff_graph(pipeline)
        return pipeline

    def build_agents(self) -> list[Agent]:
        return [
            Agent("app_planner", "Task Planner", "Analyze AppWorld goals, constraints, and completion conditions.", capabilities=["appworld_planning"]),
            Agent("app_cross_app_planner", "Task Planner", "Plan cross-application workflows, entity transfer, and ordering constraints.", capabilities=["appworld_planning", "cross_app_planning", "entity_mapping"]),
            Agent("app_docs_navigator", "API Navigator", "Find documented API names, parameters, and response schemas.", capabilities=["appworld_api_navigation", "api_documentation"]),
            Agent("app_state_navigator", "API Navigator", "Track entities, identifiers, and prerequisites from observations.", capabilities=["appworld_api_navigation", "entity_tracking"]),
            Agent("app_cross_app_navigator", "API Navigator", "Resolve API and entity mappings across multiple AppWorld applications.", capabilities=["appworld_api_navigation", "cross_app_navigation", "entity_mapping"]),
            Agent("app_query_executor", "App Executor", "Execute safe read, lookup, filtering, and aggregation API calls.", capabilities=["appworld_api_execution", "query_execution"]),
            Agent("app_transaction_executor", "App Executor", "Execute safe state-changing API calls after verifying prerequisites.", capabilities=["appworld_api_execution", "state_mutation"]),
            Agent("app_batch_executor", "App Executor", "Execute bounded pagination, batch retrieval, deduplication, and aggregation.", capabilities=["appworld_api_execution", "query_execution", "batch_execution", "pagination", "aggregation"]),
            Agent("app_evidence_verifier", "State Verifier", "Check completion evidence against the requested state.", capabilities=["appworld_state_verification", "completion_evidence"]),
            Agent("app_failure_verifier", "State Verifier", "Identify unmet conditions and concrete recovery information.", capabilities=["appworld_state_verification", "failure_diagnosis"]),
            Agent("app_cross_app_verifier", "State Verifier", "Verify entity consistency and completion evidence across applications.", capabilities=["appworld_state_verification", "cross_app_verification", "entity_mapping"]),
        ]

    def _bootstrap_team_templates(self, pipeline: CoEvolutionPipeline) -> None:
        """Seed distinct, task-conditioned teams so template choice changes real assignments."""
        memory = pipeline.collaboration_updater.memories.setdefault("appworld", CollaborationMemory("appworld"))
        templates = memory.metadata.setdefault("team_templates", [])
        common = {
            "task_types": ["appworld"],
            "required_functions_all": ["appworld_api_execution"],
            "min_subtasks": 4,
            "max_subtasks": 12,
            "role_match": "at_least",
        }
        slots = [
            {"role": "Task Planner", "count": 1},
            {"role": "API Navigator", "count": 1},
            {"role": "App Executor", "count": 1},
            {"role": "State Verifier", "count": 1},
        ]
        routing = {
            "appworld_planning": "Task Planner",
            "appworld_api_navigation": "API Navigator",
            "appworld_api_execution": "App Executor",
            "appworld_state_verification": "State Verifier",
        }
        seeded_templates = [
                {
                    "template_id": "tpl_appworld_query_v1",
                    "task_cluster": "appworld_query",
                    "description": "Read/query team: documentation navigation, query execution, evidence verification.",
                    "applicability": {**common, "operation_types": ["query"], "workflow_types": ["single_app_query"]},
                    "role_slots": slots,
                    "capability_to_roles": routing,
                    "preferred_agents_by_role": {
                        "Task Planner": ["app_planner"], "API Navigator": ["app_docs_navigator"],
                        "App Executor": ["app_query_executor"], "State Verifier": ["app_evidence_verifier"],
                    },
                    "status": "active", "successful_task_ids": [], "failed_task_ids": [], "evidence_task_ids": [], "version": 1,
                },
                {
                    "template_id": "tpl_appworld_mutation_v1",
                    "task_cluster": "appworld_mutation",
                    "description": "State-change team: entity tracking, transaction execution, failure-oriented verification.",
                    "applicability": {**common, "operation_types": ["mutation"], "workflow_types": ["single_app_mutation"]},
                    "role_slots": slots,
                    "capability_to_roles": routing,
                    "preferred_agents_by_role": {
                        "Task Planner": ["app_planner"], "API Navigator": ["app_state_navigator"],
                        "App Executor": ["app_transaction_executor"], "State Verifier": ["app_failure_verifier"],
                    },
                    "status": "active", "successful_task_ids": [], "failed_task_ids": [], "evidence_task_ids": [], "version": 1,
                },
                {
                    "template_id": "tpl_appworld_cross_app_v1",
                    "task_cluster": "appworld_cross_app_transfer",
                    "description": "Cross-app team: transfer-aware planning, entity/API mapping, execution, and consistency verification.",
                    "applicability": {**common, "workflow_types": ["cross_app_transfer"]},
                    "role_slots": slots,
                    "capability_to_roles": routing,
                    "preferred_agents_by_role": {
                        "Task Planner": ["app_cross_app_planner"],
                        "API Navigator": ["app_cross_app_navigator"],
                        "App Executor": ["app_query_executor", "app_transaction_executor"],
                        "State Verifier": ["app_cross_app_verifier"],
                    },
                    "status": "active", "successful_task_ids": [], "failed_task_ids": [], "evidence_task_ids": [], "version": 1,
                },
                {
                    "template_id": "tpl_appworld_batch_v1",
                    "task_cluster": "appworld_batch_aggregation",
                    "description": "Batch team: documented navigation, bounded pagination and aggregation, and evidence verification.",
                    "applicability": {**common, "workflow_types": ["batch_aggregation"]},
                    "role_slots": slots,
                    "capability_to_roles": routing,
                    "preferred_agents_by_role": {
                        "Task Planner": ["app_planner"],
                        "API Navigator": ["app_docs_navigator", "app_state_navigator"],
                        "App Executor": ["app_batch_executor"],
                        "State Verifier": ["app_evidence_verifier"],
                    },
                    "status": "active", "successful_task_ids": [], "failed_task_ids": [], "evidence_task_ids": [], "version": 1,
                },
            ]
        existing_ids = {str(item.get("template_id")) for item in templates if isinstance(item, dict)}
        templates.extend(
            template for template in seeded_templates
            if template["template_id"] not in existing_ids
        )

    def _bootstrap_seed_handoff_graph(self, pipeline: CoEvolutionPipeline) -> None:
        """Install immutable role-level fallback edges; learned rules remain agent-specific."""
        memory = pipeline.collaboration_updater.memories.setdefault("appworld", CollaborationMemory("appworld"))
        graph = memory.metadata.setdefault("protocol_graph", {})
        seeds = [
            (
                "seed_role_planner_to_navigator",
                "Task Planner",
                "API Navigator",
                "Provide the task goal, constraints, relevant apps, unresolved entities, and expected evidence.",
                ["goal", "constraints", "relevant_apps", "unresolved_entities", "expected_evidence"],
            ),
            (
                "seed_role_navigator_to_executor",
                "API Navigator",
                "App Executor",
                "Provide one documented API contract with parameters, authentication, prerequisites, and expected output.",
                ["selected_api", "parameters", "authentication", "preconditions", "expected_output"],
            ),
            (
                "seed_role_executor_to_verifier",
                "App Executor",
                "State Verifier",
                "Provide the executed API, concrete arguments, real observation, errors, and observed state change.",
                ["executed_api", "arguments", "observation", "errors", "state_change"],
            ),
            (
                "seed_role_verifier_to_navigator",
                "State Verifier",
                "API Navigator",
                "Provide the unmet condition, missing evidence, and the next API information that must be resolved.",
                ["unmet_condition", "missing_evidence", "next_information_need"],
            ),
            (
                "seed_role_verifier_to_executor",
                "State Verifier",
                "App Executor",
                "Provide the verified current state, unmet condition, and the single next action objective.",
                ["current_state", "unmet_condition", "next_action_objective"],
            ),
        ]
        for protocol_id, from_role, to_role, instruction, required_fields in seeds:
            graph.setdefault(
                protocol_id,
                {
                    "protocol_id": protocol_id,
                    "edge_scope": "role_seed",
                    "from_role": from_role,
                    "to_role": to_role,
                    "instruction": instruction,
                    "payload_schema": {"required_fields": required_fields},
                    "enforcement": "soft",
                    "applicability": {"task_types": ["appworld"]},
                    "status": "active_seed",
                    "source": "initialization",
                    "version": 1,
                },
            )

    def build_seed_skills(self) -> list[Skill]:
        return [
            Skill("appworld_planning", "AppWorld Goal Planning", "shared", ["appworld_planning"], "Identify goal constraints before API actions.", metadata={"seed_skill": True}),
            Skill("appworld_navigation", "AppWorld API Navigation", "shared", ["appworld_api_navigation"], "Use allowed apps and observations to select the next API call.", metadata={"seed_skill": True}),
            Skill("appworld_execution", "AppWorld Safe Execution", "shared", ["appworld_api_execution"], "Make one safe API action, inspect output, and iterate.", metadata={"seed_skill": True}),
            Skill("appworld_verification", "AppWorld State Verification", "shared", ["appworld_state_verification"], "Summarize completion evidence without accessing hidden state.", metadata={"seed_skill": True}),
        ]

    def _run_split(
        self,
        split: str,
        task_ids: list[str] | None,
        limit: int | None,
        *,
        update: bool,
        use_team_templates: bool,
    ) -> dict[str, float]:
        selected = task_ids[:limit] if task_ids is not None else self.adapter.load_task_ids(split, limit)
        pipeline = self.build_pipeline()
        rows: list[dict[str, Any]] = []
        for task_id in selected:
            committed = self.committed_result(split, task_id, update=update)
            if committed is not None:
                self._write_row_once(f"{split}_results.jsonl", committed)
                rows.append(committed)
                continue
            result = self._run_one(pipeline, task_id, update, use_team_templates, run_label=split)
            row = self._result_row(task_id, split, result)
            if update:
                self.bank_store.save(
                    private_bank=pipeline.private_bank,
                    shared_bank=pipeline.shared_bank,
                    failure_bank=pipeline.failure_bank,
                    collaboration_updater=pipeline.collaboration_updater,
                    transaction_id=self.transaction_id(split, task_id),
                    metadata={"result_row": row, "split": split, "task_id": task_id},
                )
            self.task_commits.commit(split, task_id, row)
            self._write_row_once(f"{split}_results.jsonl", row)
            rows.append(row)
        return self._summary(rows)

    def transaction_id(self, split: str, task_id: str) -> str:
        return f"{self.experiment_name}:{split}:{task_id}"

    def committed_result(
        self, split: str, task_id: str, *, update: bool
    ) -> dict[str, Any] | None:
        if update:
            metadata = self.bank_store.transaction_metadata(
                self.transaction_id(split, task_id)
            )
            row = metadata.get("result_row") if isinstance(metadata, dict) else None
            if isinstance(row, dict):
                self.task_commits.commit(split, task_id, row)
                return dict(row)
            return None
        return self.task_commits.load(split, task_id)

    def _write_row_once(self, filename: str, row: dict[str, Any]) -> None:
        path = self.output_dir / filename
        task_id = str(row.get("task_id", ""))
        if task_id and task_id in {
            str(item.get("task_id")) for item in JsonlStore(path).load_all()
        }:
            return
        JsonlStore(path).append(row)

    def _run_one(
        self,
        pipeline: CoEvolutionPipeline,
        task_id: str,
        update: bool,
        use_team_templates: bool,
        run_label: str,
    ) -> dict[str, object]:
        experiment_name = f"{self.experiment_name}_{run_label}"
        with self.adapter.task_world(task_id, experiment_name, self.max_actions) as world:
            prompt = self.adapter.task_prompt(world, task_id)
            task_spec, plan = pipeline.coordinator.prepare(
                prompt,
                task_type="appworld",
                collaboration_memory=pipeline.collaboration_updater.memories.get("appworld"),
                use_team_templates=use_team_templates,
                allow_protocol_candidates=update,
            )
            executor = AppWorldRolloutExecutor(
                pipeline.agents,
                pipeline.private_bank.all_skills() + pipeline.shared_bank.list_all(),
                pipeline.llm_client,
                self.max_actions,
            )
            trajectory = executor.run(world, task_spec, plan)
            evaluation = self.adapter.evaluate(world, trajectory)
        return pipeline.complete_task_run(task_spec, plan, trajectory, evaluation, "appworld", update)

    def _result_row(self, task_id: str, split: str, result: dict[str, object]) -> dict[str, Any]:
        trajectory = result["trajectory"]
        evaluation = result["evaluation"]
        return {
            "split": split,
            "task_id": task_id,
            "task_score": evaluation.task_score,
            "task_completed": trajectory.metadata.get("task_completed", False),
            "environment_event_count": len(trajectory.environment_events),
            "assignment_metadata": result["assignment_metadata"],
            "appworld_report": evaluation.metadata.get("appworld_report", {}),
        }

    def _write_rows(self, filename: str, rows: list[dict[str, Any]]) -> None:
        store = JsonlStore(self.output_dir / filename)
        for row in rows:
            store.append(row)

    def _summary(self, rows: list[dict[str, Any]]) -> dict[str, float]:
        if not rows:
            return {"num_tasks": 0.0, "avg_task_score": 0.0, "success_rate": 0.0}
        return {
            "num_tasks": float(len(rows)),
            "avg_task_score": sum(float(row["task_score"]) for row in rows) / len(rows),
            "success_rate": sum(1.0 for row in rows if float(row["task_score"]) == 1.0) / len(rows),
        }

    def _paired_summary(self, rows: list[dict[str, Any]]) -> dict[str, float]:
        if not rows:
            return {"num_tasks": 0.0, "mean_score_delta": 0.0, "template_win_rate": 0.0}
        return {
            "num_tasks": float(len(rows)),
            "mean_score_delta": sum(float(row["score_delta"]) for row in rows) / len(rows),
            "template_win_rate": sum(1.0 for row in rows if row["template_win"]) / len(rows),
        }
