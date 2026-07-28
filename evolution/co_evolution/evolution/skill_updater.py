from __future__ import annotations

from copy import deepcopy
from hashlib import sha1

from co_evolution.llm.client import LLMClient
from co_evolution.schemas import Evaluation, Skill, SkillEditProposal, SkillEvolutionRecord, Trajectory
from co_evolution.skills.failure_bank import FailurePatternBank
from co_evolution.skills.private_bank import PrivateSkillBank
from co_evolution.skills.reviewer import SkillReviewer
from co_evolution.skills.shared_bank import SharedSkillBank
from .probe_validator import ProbeValidator
from .probe_runner import CheapProxyProbeRunner, ProbeRunner
from .outcome_attribution import assess_evolution_outcome
from .skill_builder import LLMSkillBuilder
from .skill_content_editor import SkillContentEditor
from .self_experience_adapter import AgentSkillExperience, LLMReflectionProvider, SelfExperienceAdapter, SkillReflection
from .skill_proposal_builder import SkillProposalBuilder


class SkillUpdater:
    PRIVATE_SKILL_PROMOTION_MIN_EVIDENCE = 2
    SHARED_SKILL_MIN_SOURCE_AGENTS = 2
    MAX_PENDING_PROBE_FAILURES = 3

    def __init__(
        self,
        private_bank: PrivateSkillBank,
        shared_bank: SharedSkillBank,
        reviewer: SkillReviewer,
        validator: ProbeValidator,
        failure_bank: FailurePatternBank | None = None,
        proposal_builder: SkillProposalBuilder | None = None,
        content_editor: SkillContentEditor | None = None,
        probe_runner: ProbeRunner | None = None,
        llm_client: LLMClient | None = None,
        self_experience_adapter: SelfExperienceAdapter | None = None,
        skill_builder: LLMSkillBuilder | None = None,
        agent_roles: dict[str, str] | None = None,
    ) -> None:
        self.private_bank = private_bank
        self.shared_bank = shared_bank
        self.reviewer = reviewer
        self.validator = validator
        self.failure_bank = failure_bank or FailurePatternBank()
        self.proposal_builder = proposal_builder or SkillProposalBuilder()
        self.content_editor = content_editor or SkillContentEditor(llm_client)
        self.probe_runner = probe_runner or CheapProxyProbeRunner()
        self.self_experience_adapter = self_experience_adapter or SelfExperienceAdapter(
            LLMReflectionProvider(llm_client) if llm_client else None
        )
        self.skill_builder = skill_builder or LLMSkillBuilder(llm_client, self.self_experience_adapter)
        self.agent_roles = dict(agent_roles or {})

    def update(
        self,
        trajectory: Trajectory,
        evaluation: Evaluation,
    ) -> SkillEvolutionRecord:
        record = SkillEvolutionRecord(task_id=trajectory.task_id)
        outcome = assess_evolution_outcome(trajectory, evaluation)
        record.metadata["outcome_attribution"] = dict(outcome)
        self._record_pending_skill_probe_outcomes(trajectory, outcome, record)
        if not outcome["skill_learning_eligible"]:
            record.metadata["skill_update_skipped"] = outcome["category"]
            record.metadata["private_skill_count"] = len(self.private_bank.all_skills())
            record.metadata["shared_skill_count"] = len(self.shared_bank.list_all())
            record.metadata["failure_pattern_count"] = len(self.failure_bank.list_all())
            record.metadata["skill_edit_counts"] = {}
            record.metadata["rl_update_enabled"] = False
            record.metadata["self_experience_count"] = 0
            record.metadata["agent_experience_count"] = 0
            return record

        prior_management_context = trajectory.metadata.get("skill_management_evaluation")
        trajectory.metadata["skill_management_evaluation"] = {
            "task_score": evaluation.task_score,
            "subtask_scores": evaluation.subtask_scores,
            "failure_analysis": evaluation.failure_analysis,
            "feedback_available": evaluation.feedback_available,
            "feedback_source": evaluation.feedback_source,
        }
        try:
            experiences = self.self_experience_adapter.to_skill_experiences(
                trajectory,
                self._find_skill,
                calls=self._reflection_calls(trajectory, evaluation),
            )
            self._canonicalize_experience_roles(experiences)
        finally:
            if prior_management_context is None:
                trajectory.metadata.pop("skill_management_evaluation", None)
            else:
                trajectory.metadata["skill_management_evaluation"] = prior_management_context
        if not experiences and trajectory.failures and evaluation.feedback_available:
            experiences = self._failure_experience_fragments(trajectory, evaluation)
            if experiences:
                trajectory.metadata["failure_experience_fallback"] = True
        reflections = self.skill_builder.build(
            trajectory,
            experiences,
            self._find_skill,
            self.private_bank.all_skills() + self.shared_bank.list_all(),
        )
        edits = self.proposal_builder.build(trajectory, reflections)
        record.skill_edits = self.validator.validate_edits(edits)
        self._apply_skill_edits(trajectory, evaluation, record)

        # A structured decision is the primary representation of a failure. Keep
        # generic failure patterns only as a fallback when no agent could review it.
        if not reflections:
            for pattern in self.reviewer.review_failures(trajectory, evaluation):
                self.failure_bank.add(pattern)
                record.failure_patterns.append(pattern)

        record.metadata["private_skill_count"] = len(self.private_bank.all_skills())
        record.metadata["shared_skill_count"] = len(self.shared_bank.list_all())
        record.metadata["failure_pattern_count"] = len(self.failure_bank.list_all())
        record.metadata["skill_edit_counts"] = self._edit_counts(record.skill_edits)
        record.metadata["rl_update_enabled"] = False
        record.metadata["self_experience_count"] = len(reflections)
        record.metadata["agent_experience_count"] = len(experiences)
        record.metadata["agent_experiences"] = [experience.to_dict() for experience in experiences]
        record.metadata["skill_builder_diagnostics"] = list(self.skill_builder.diagnostics)
        provider = self.self_experience_adapter.reflection_provider
        record.metadata["skill_reflection_diagnostics"] = list(
            getattr(provider, "diagnostics", [])
        )
        record.metadata["reflection_normalizer_diagnostics"] = list(
            self.self_experience_adapter.diagnostics
        )
        record.metadata["skill_management_decisions"] = [
            {
                "agent_id": reflection.agent_id,
                "subtask_id": reflection.subtask_id,
                "decision": reflection.decision,
                "strict": reflection.strict_decision,
            }
            for reflection in reflections
        ]
        record.metadata["rejected_skill_decisions"] = [
            {
                "action": edit.action,
                "agent_id": edit.agent_id,
                "reason": edit.rejection_reason,
            }
            for edit in record.skill_edits
            if edit.status == "rejected"
        ]
        return record

    def _failure_experience_fragments(
        self,
        trajectory: Trajectory,
        evaluation: Evaluation,
    ) -> list[AgentSkillExperience]:
        calls = self._reflection_calls(trajectory, evaluation)
        if not calls:
            return []
        return [
            self._failure_experience_fragment(call, trajectory, evaluation)
            for call in calls
        ]

    def _failure_experience_fragment(
        self,
        call,
        trajectory: Trajectory,
        evaluation: Evaluation,
    ) -> AgentSkillExperience:
        last_observation = ""
        if trajectory.environment_events:
            last_observation = str(trajectory.environment_events[-1].get("output", "")).strip()
        facts = [
            {"source": "evaluator", "fact": str(item).strip()}
            for item in evaluation.failure_analysis or trajectory.failures
            if str(item).strip()
        ]
        if last_observation:
            facts.append({"source": "environment", "fact": last_observation[:500]})
        output = str(call.output_text or "").strip()
        failure_summary = " | ".join(str(item).strip() for item in evaluation.failure_analysis or trajectory.failures if str(item).strip())
        local_root_cause, better_strategy = self._local_failure_analysis(call, trajectory, failure_summary)
        reusable_pattern = (
            f"The subtask failed after output '{output[:350]}' and the environment/evaluator reported "
            f"'{(last_observation or failure_summary)[:500]}'. A reusable procedure must handle this "
            "specific observed state or prerequisite before repeating the failed action."
        )
        return AgentSkillExperience(
            agent_id=call.agent_id,
            subtask_id=call.subtask_id,
            skill_id=call.skill_id,
            evidence_task_id=trajectory.task_id,
            analysis={
                "task_goal": str(call.input_text or "")[:1000],
                "approach_taken": [output[:1000]] if output else [],
                "effective_actions": [],
                "ineffective_actions": [
                    {
                        "action": output[:500],
                        "outcome": (last_observation or failure_summary)[:700],
                    }
                ],
                "decision_points": [],
                "root_cause": local_root_cause[:1000],
                "better_strategy": better_strategy,
            },
            evidence={
                "trajectory_facts": facts,
            },
            applicability={
                "role": self.agent_roles.get(call.agent_id, call.agent_id),
                "environment": str(trajectory.metadata.get("environment", "general")),
            },
            skill_signal="selected_skill_gap" if call.skill_id else "new_reusable_pattern",
            reusable_pattern=reusable_pattern,
            suggested_change={},
        )

    def _reflection_calls(self, trajectory: Trajectory, evaluation: Evaluation):
        """Let every participating agent assess its own local skill coverage."""
        return list(trajectory.skill_calls)

    def _is_seed_skill(self, skill_id: str) -> bool:
        skill = self._find_skill(skill_id)
        return bool(skill and skill.metadata.get("seed_skill") is True)

    def _canonicalize_experience_roles(self, experiences: list[AgentSkillExperience]) -> None:
        for experience in experiences:
            role = self.agent_roles.get(experience.agent_id)
            if role:
                experience.applicability["role"] = role

    def _local_failure_analysis(self, call, trajectory: Trajectory, fallback: str) -> tuple[str, list[str]]:
        observations: list[str] = []
        strategies: list[str] = []
        output = str(call.output_text or "").strip()
        if output:
            normalized = output.lower()
            if "blocked:" in normalized or "failed" in normalized or "error" in normalized:
                observations.append(f"Agent output reported: {output[:500]}")
        context = f"{call.input_text}\n{call.output_text}".lower()
        validation_markers = [
            marker
            for marker in (
                "selected_api must be non-empty",
                "payload must be a json object",
                "no valid actioncontract",
                "did not provide documented business apis",
                "authentication was required",
            )
            if marker in context
        ]
        if validation_markers:
            observations.append(
                "Observed runtime validation conditions: " + "; ".join(validation_markers)
            )
            strategies.append(
                "Resolve the observed runtime validation conditions before repeating the blocked action."
            )
        for event in trajectory.protocol_events:
            if not isinstance(event, dict) or event.get("to_agent") != call.agent_id:
                continue
            missing = event.get("missing_fields") or event.get("missing_information") or []
            if event.get("rework_required") or event.get("receiver_status") in {"blocked", "failed"}:
                observations.append(
                    "Incoming handoff left the receiver in state "
                    f"'{event.get('receiver_status', 'rework_required')}'"
                    + (f" with missing fields {list(missing)}" if missing else "")
                    + "."
                )
                strategies.append(
                    "Require the missing or invalid upstream information to be corrected before execution."
                )
        root_cause = " ".join(observations).strip() or fallback or "Observed task execution failure."
        return root_cause, list(dict.fromkeys(strategies))

    def _record_pending_skill_probe_outcomes(
        self,
        trajectory: Trajectory,
        outcome: dict[str, object],
        record: SkillEvolutionRecord,
    ) -> None:
        seen: set[str] = set()
        for call in trajectory.skill_calls:
            if not call.skill_id or call.skill_id in seen:
                continue
            skill = self.private_bank.find(call.skill_id)
            if not skill or skill.status != "pending" or not skill.metadata.get("probe_ready"):
                continue
            seen.add(skill.id)
            self._append_metadata_task(skill, "probe_task_ids", trajectory.task_id)
            if outcome.get("task_succeeded"):
                self._append_metadata_task(skill, "successful_probe_task_ids", trajectory.task_id)
                self._record_skill_success(skill, trajectory.task_id)
                if self._should_promote_private_candidate(skill):
                    self._promote_private_skill(skill, trajectory.task_id, record)
            elif outcome.get("rollout_valid"):
                self._append_metadata_task(skill, "failed_probe_task_ids", trajectory.task_id)
                failures = skill.metadata.get("failed_probe_task_ids", [])
                if isinstance(failures, list) and len(set(failures)) >= self.MAX_PENDING_PROBE_FAILURES:
                    skill.status = "rejected"
                    skill.metadata["lifecycle_status"] = "rejected"
                    skill.metadata["rejected_reason"] = "pending skill failed its bounded training probes"
            else:
                self._append_metadata_task(skill, "inconclusive_probe_task_ids", trajectory.task_id)

    def _append_metadata_task(self, skill: Skill, key: str, task_id: str) -> None:
        values = skill.metadata.setdefault(key, [])
        if isinstance(values, list) and task_id not in values:
            values.append(task_id)

    def _apply_skill_edits(
        self,
        trajectory: Trajectory,
        evaluation: Evaluation,
        record: SkillEvolutionRecord,
    ) -> None:
        for edit in record.skill_edits:
            if edit.status not in {"accepted", "pending", "rejected"}:
                continue
            if edit.action == "create" and edit.status == "accepted" and edit.candidate_skill:
                validated_success = (
                    evaluation.feedback_available
                    and evaluation.task_score >= 0.65
                    and not trajectory.failures
                )
                self._record_private_skill_candidate(
                    edit.candidate_skill,
                    trajectory.task_id,
                    record,
                    validated_success=validated_success,
                )
            elif edit.action == "retain" and edit.target_skill_id:
                self._retain_skill(edit.target_skill_id, trajectory.task_id, evaluation, record)
            elif edit.action == "refine" and edit.target_skill_id:
                self._mark_refine(edit, trajectory, evaluation, record)
            elif edit.action == "retire" and edit.target_skill_id:
                self._retire_skill(edit.target_skill_id, trajectory.task_id, record)

    def _record_private_skill_candidate(
        self,
        skill: Skill,
        task_id: str,
        record: SkillEvolutionRecord,
        *,
        validated_success: bool,
    ) -> None:
        owner = skill.metadata.get("owner_agent") or skill.owner_agent
        skill.owner_agent = owner
        if not owner:
            return
        candidate_key = self._candidate_skill_key(skill)
        existing = self._find_private_skill_by_candidate_key(candidate_key)
        if existing:
            self._merge_candidate_skill(existing, skill)
            target = existing
        else:
            target = skill
            target.status = "pending"
            target.scope = "private"
            target.metadata["candidate_key"] = candidate_key
            target.metadata["lifecycle_status"] = "candidate"
            target.metadata["evidence_count"] = 0
            target.metadata.setdefault("source_task_ids", [])
            target.metadata.setdefault("failure_support_task_ids", [])
            target.metadata["probe_ready"] = True
            self.private_bank.add(target)

        if validated_success:
            self._record_skill_success(target, task_id)
        else:
            unvalidated = target.metadata.setdefault("unvalidated_task_ids", [])
            if isinstance(unvalidated, list) and task_id not in unvalidated:
                unvalidated.append(task_id)
            self._append_metadata_task(target, "failure_support_task_ids", task_id)
            support = target.metadata.get("failure_support_task_ids", [])
            target.metadata["support_count"] = len(set(support)) if isinstance(support, list) else 0
            target.metadata["pending_validation"] = True
            target.metadata["failure_derived"] = True
        target.metadata["evidence_count"] = len(set(target.metadata.get("source_task_ids", [])))
        if target.status == "active":
            record.retained_skills.append(target.id)
            promoted = self._maybe_promote_shared(target, task_id) if validated_success else None
            if promoted:
                record.shared_promotions.append(promoted)
            return
        if self._should_promote_private_candidate(target):
            self._promote_private_skill(target, task_id, record)
        else:
            record.metadata.setdefault("candidate_private_skills", []).append(target.id)

    def _merge_candidate_skill(self, existing: Skill, candidate: Skill) -> None:
        evidence = existing.metadata.setdefault("self_experience_evidence", [])
        if isinstance(evidence, list):
            evidence.append(candidate.metadata.get("self_experience", {}))
        existing.metadata["last_candidate_id"] = candidate.id
        existing.metadata["probe_ready"] = True
        for trigger in candidate.trigger:
            if trigger not in existing.trigger:
                existing.trigger.append(trigger)

    def _should_promote_private_candidate(self, skill: Skill) -> bool:
        evidence_count = int(skill.metadata.get("evidence_count", 0) or 0)
        return (
            skill.status != "active"
            and evidence_count >= self.PRIVATE_SKILL_PROMOTION_MIN_EVIDENCE
            and not skill.failure_cases
        )

    def _retire_skill(self, skill_id: str, task_id: str, record: SkillEvolutionRecord) -> None:
        skill = self._find_skill(skill_id)
        if not skill:
            return
        skill.status = "deprecated"
        skill.metadata["lifecycle_status"] = "deprecated"
        skill.metadata["retired_at_task_id"] = task_id
        record.refined_skills[skill_id] = "Retired from active retrieval by agent reflection."

    def _promote_private_skill(
        self,
        skill: Skill,
        task_id: str,
        record: SkillEvolutionRecord,
    ) -> None:
        skill.status = "active"
        skill.metadata["lifecycle_status"] = "active"
        skill.metadata["promoted_at_task_id"] = task_id
        record.accepted_private_skills.append(skill)
        promoted = self._maybe_promote_shared(skill, task_id)
        if promoted:
            record.shared_promotions.append(promoted)

    def _retain_skill(
        self,
        skill_id: str,
        task_id: str,
        evaluation: Evaluation,
        record: SkillEvolutionRecord,
    ) -> None:
        skill = self.private_bank.find(skill_id) or self.shared_bank.find(skill_id)
        if not skill:
            return
        succeeded = evaluation.feedback_available and evaluation.task_score >= 0.65
        if succeeded:
            self._record_skill_success(skill, task_id)
        else:
            reviewed = skill.metadata.setdefault("reviewed_failure_task_ids", [])
            if isinstance(reviewed, list) and task_id not in reviewed:
                reviewed.append(task_id)
        record.retained_skills.append(skill_id)
        if succeeded and skill.scope == "private":
            promoted = self._maybe_promote_shared(skill, task_id)
            if promoted:
                record.shared_promotions.append(promoted)

    def _mark_refine(
        self,
        edit: SkillEditProposal,
        trajectory: Trajectory,
        evaluation: Evaluation,
        record: SkillEvolutionRecord,
    ) -> None:
        if not edit.target_skill_id:
            return
        skill = self.private_bank.find(edit.target_skill_id) or self.shared_bank.find(edit.target_skill_id)
        if not skill:
            return
        reason = edit.evidence.get("reason", "trajectory-informed refine proposal")
        skill.metadata["pending_refine_reason"] = reason
        skill.metadata["last_probe_tasks"] = edit.probe_tasks
        if edit.status == "rejected":
            self._record_skill_failure(skill, trajectory.task_id)
            return
        if edit.status == "pending":
            record.refined_skills[edit.target_skill_id] = f"Pending refine: {reason}"
            return

        old_snapshot = deepcopy(skill)
        revised = self.content_editor.rewrite(skill, edit, trajectory, evaluation)
        probe_result = self.probe_runner.compare_refine(old_snapshot, revised, edit)
        skill.metadata["last_refine_probe"] = {
            "accepted": probe_result.accepted,
            "reason": probe_result.reason,
        }
        if not probe_result.accepted:
            record.refined_skills[edit.target_skill_id] = f"Proxy rejected refine: {probe_result.reason}"
            return

        self._apply_revised_skill(skill, revised, old_snapshot, edit, trajectory.task_id)
        outcome = assess_evolution_outcome(trajectory, evaluation)
        if outcome["task_succeeded"]:
            self._record_skill_success(skill, trajectory.task_id)
        else:
            reviewed = skill.metadata.setdefault("reviewed_failure_task_ids", [])
            if isinstance(reviewed, list) and trajectory.task_id not in reviewed:
                reviewed.append(trajectory.task_id)
            skill.metadata["last_refine_outcome"] = outcome["category"]
        record.refined_skills[edit.target_skill_id] = (
            "Refined skill content: "
            f"procedure_changed={old_snapshot.procedure != skill.procedure}, "
            f"trigger_changed={old_snapshot.trigger != skill.trigger}, "
            f"failure_guards_changed={old_snapshot.failure_guards != skill.failure_guards}"
        )

    def _apply_revised_skill(
        self,
        skill: Skill,
        revised: Skill,
        old_snapshot: Skill,
        edit: SkillEditProposal,
        task_id: str,
    ) -> None:
        history = skill.metadata.setdefault("version_history", [])
        if isinstance(history, list):
            history.append(
                {
                    "task_id": task_id,
                    "name": old_snapshot.name,
                    "trigger": list(old_snapshot.trigger),
                    "procedure": old_snapshot.procedure,
                    "reason": edit.evidence.get("reason", ""),
                }
            )
        version = int(skill.metadata.get("version", 1) or 1)
        skill.metadata["version"] = version + 1
        skill.metadata["last_refine_reason"] = edit.evidence.get("reason", "")
        skill.metadata["refine_evidence"] = edit.evidence
        skill.name = revised.name
        skill.trigger = list(revised.trigger)
        skill.procedure = revised.procedure
        skill.input_schema = dict(revised.input_schema)
        skill.output_schema = dict(revised.output_schema)
        skill.applicability = dict(revised.applicability)
        skill.procedure_steps = list(revised.procedure_steps)
        skill.failure_guards = list(revised.failure_guards)

    def _record_skill_success(self, skill: Skill, task_id: str) -> None:
        if task_id not in skill.success_cases:
            skill.success_cases.append(task_id)
        source_task_ids = skill.metadata.setdefault("source_task_ids", [])
        if isinstance(source_task_ids, list) and task_id not in source_task_ids:
            source_task_ids.append(task_id)
        skill.metadata["success_count"] = len(skill.success_cases)
        skill.metadata["failure_count"] = len(skill.failure_cases)
        skill.metadata["evidence_count"] = len(set(source_task_ids))
        skill.metadata.setdefault("lifecycle_status", skill.status)

    def _record_skill_failure(self, skill: Skill, task_id: str) -> None:
        if task_id not in skill.failure_cases:
            skill.failure_cases.append(task_id)
        skill.metadata["success_count"] = len(skill.success_cases)
        skill.metadata["failure_count"] = len(skill.failure_cases)
        skill.metadata.setdefault("lifecycle_status", skill.status)

    def _maybe_promote_shared(self, skill: Skill, task_id: str) -> Skill | None:
        key = self._promotion_key(skill)
        sources = self._private_promotion_sources(key)
        source_agents = sorted({skill.owner_agent for skill in sources if skill.owner_agent})
        if len(source_agents) < self.SHARED_SKILL_MIN_SOURCE_AGENTS:
            return None
        source_ids = sorted({skill.id for skill in sources})
        shared_id = f"shared_{sha1(key.encode('utf-8')).hexdigest()[:10]}"
        existing = self.shared_bank.find(shared_id) or next(
            (
                item
                for item in self.shared_bank.list_all()
                if item.metadata.get("promotion_key") == key
            ),
            None,
        )
        if existing is not None:
            return None
        success_cases = sorted(
            {task for source in sources for task in source.success_cases}
        )
        promoted = Skill(
            id=shared_id,
            name=f"Shared skill: {skill.name}",
            scope="shared",
            trigger=list(skill.trigger),
            procedure=skill.procedure,
            input_schema=dict(skill.input_schema),
            output_schema=dict(skill.output_schema),
            applicability=self._shared_applicability(sources, source_agents),
            procedure_steps=list(skill.procedure_steps),
            failure_guards=list(skill.failure_guards),
            status="active",
            success_cases=success_cases,
            metadata={
                "promotion_key": key,
                "lifecycle_status": "active",
                "promoted_at_task_id": task_id,
                "source_private_skill_ids": source_ids,
                "source_agents": source_agents,
                "source_success_task_ids": success_cases,
            },
        )
        self.shared_bank.add(promoted)
        return promoted

    def _private_promotion_sources(self, key: str) -> list[Skill]:
        return [
            skill
            for skill in self.private_bank.all_skills()
            if skill.status == "active" and self._promotion_key(skill) == key
        ]

    def _shared_applicability(
        self, sources: list[Skill], source_agents: list[str]
    ) -> dict[str, object]:
        environments = {
            str(skill.applicability.get("environment", "")).strip()
            for skill in sources
            if str(skill.applicability.get("environment", "")).strip()
        }
        roles = {
            str(skill.applicability.get("role", "")).strip()
            for skill in sources
            if str(skill.applicability.get("role", "")).strip()
            and str(skill.applicability.get("role", "")).strip() not in source_agents
        }
        applicability: dict[str, object] = {"applicable_agent_ids": source_agents}
        if len(environments) == 1:
            applicability["environment"] = next(iter(environments))
        if len(roles) == 1:
            applicability["role_family"] = next(iter(roles))
        return applicability

    def _promotion_key(self, skill: Skill) -> str:
        trigger = "|".join(sorted(item.strip().lower() for item in skill.trigger if item.strip()))
        procedure = " ".join(skill.procedure.lower().split())
        environment = str(skill.applicability.get("environment", "")).strip().lower()
        return f"{environment}#{trigger or skill.name.lower()}#{procedure}"

    def _candidate_skill_key(self, skill: Skill) -> str:
        owner = skill.owner_agent or str(skill.metadata.get("owner_agent", ""))
        trigger_key = "|".join(sorted(item.lower() for item in skill.trigger))
        role = str(skill.applicability.get("role", "")).lower()
        preconditions = "|".join(sorted(str(item).lower() for item in skill.applicability.get("preconditions", []) if item))
        return f"{owner}|{role}|{trigger_key or skill.name.lower()}|{preconditions}"

    def _find_skill(self, skill_id: str) -> Skill | None:
        return self.private_bank.find(skill_id) or self.shared_bank.find(skill_id)

    def _find_private_skill_by_candidate_key(self, candidate_key: str) -> Skill | None:
        for skill in self.private_bank.all_skills():
            if skill.metadata.get("candidate_key") == candidate_key:
                return skill
        return None

    def _edit_counts(self, edits: list[SkillEditProposal]) -> dict[str, int]:
        counts = {
            "create": 0,
            "refine": 0,
            "retain": 0,
            "retire": 0,
            "promote": 0,
            "accepted": 0,
            "pending": 0,
            "rejected": 0,
        }
        for edit in edits:
            counts[edit.action] += 1
            counts[edit.status] += 1
        return counts
