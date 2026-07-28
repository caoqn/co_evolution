# Co-Evolution 多智能体技能演化系统：代码说明

## 1. 系统定位与真实执行闭环

本项目实现的是一个以“任务分解 - 角色分配 - 技能检索 - DAG 规划 - 多智能体执行 - 外部评估 - 技能与协作记忆更新”为主线的原型系统。通用任务使用 `Executor`；AppWorld 使用单独的 `AppWorldRolloutExecutor`，因为该环境要求真实 API 调用、状态观测和官方评测。

对一个 AppWorld 任务，数据流是：

```text
AppWorld task instruction
  -> AppWorldTaskDecomposer -> TaskSpec
  -> RoleAssigner (+ team templates) -> {subtask_id: agent_id}
  -> LLMCollaborationPlanner -> Plan(DAG, skill choice, handoff protocols)
  -> AppWorldRolloutExecutor -> Trajectory
  -> AppWorldAdapter.evaluate -> Evaluation
  -> SkillUpdater + CollaborationUpdater -> skill banks + collaboration memory
  -> BankStore -> persistent JSON files
```

`TaskSpec`、`Plan`、`Trajectory`、`Evaluation` 是各模块的稳定接口。它们不是 LLM 的自由文本，而是 Python dataclass；LLM 输出必须经过 JSON 解析和结构检查后才能进入后续模块。

## 2. 核心数据结构：`schemas.py`

文件：[schemas.py](../co_evolution/schemas.py)

- `Agent`：静态 agent 配置，包含 `id`、`role`、`profile`、`capabilities`、私有技能引用和协作档案。
- `Skill`：规范化技能对象。核心字段为 `id`、`scope`、`trigger`、`procedure`、`owner_agent`、输入输出 schema、适用条件、步骤化 procedure、failure guards、状态和成功/失败案例。
- `ProcedureStep` 与 `normalize_procedure_steps`：将历史字符串 procedure 迁移为带 `step_id` 的步骤列表，保证技能修改时可定位步骤。
- `Subtask`：分解后的子任务，强制描述其 `required_role`、`required_functions` 与依赖子任务。
- `TaskSpec`：一次任务分解结果；`metadata.decomposition_source` 记录其来自 LLM 还是规则回退。
- `PlanStep`/`Plan`：每个步骤绑定一个子任务、被分配 agent、可选技能、输入 artifact、输出 artifact 以及 handoff protocol；`Plan` 记录执行层与规划来源。
- `Trajectory`：执行证据的总容器，含 agent 消息、技能调用、artifact、协议事件、环境事件、失败信息和元数据。
- `Evaluation`：任务/子任务得分、失败分析、反馈是否真实可用及反馈来源。
- `SkillEditProposal`/`SkillEvolutionRecord`：技能更新的结构化提案与最终生命周期记录。

因此，技能、团队模板、协议和任务轨迹均可持久化和审计，而不只是保留在 prompt 中。

## 3. 总入口与生命周期：`pipeline.py`

文件：[pipeline.py](../co_evolution/pipeline.py)

`CoEvolutionPipeline` 在构造时装配：三个 bank、检索器、协调器、默认 evaluator、技能更新器、协作更新器和轨迹日志器。

`run_task(raw_task, task_type, update, use_team_templates)` 的输入是自然语言任务，输出是一个字典，包含 `task_spec`、`plan`、`trajectory`、`evaluation`、`skill_evolution`、导出的 skill bank、协作记忆和分配/规划元数据。

其步骤为：

1. `Coordinator.prepare` 生成任务规格和计划。
2. 通用 `Executor` 执行计划，产出 trajectory。
3. `Evaluator` 打分。
4. `complete_task_run` 记录 trajectory；训练模式下调用技能反思/更新与协作反思/更新。

AppWorld 不直接调用 `run_task` 的通用 executor，而是在 `experiments/appworld.py` 中复用其协调、更新和持久化部分，替换为 AppWorld 专用执行器和官方评测器。这是为了保证环境状态只由专用执行器改变。

## 4. 任务分解：`planning/decomposer.py`

文件：[decomposer.py](../co_evolution/planning/decomposer.py)

`TaskDecomposer.decompose(raw_task)` 是第一处真实 LLM 调用。输入是原始任务文本，输出为 `TaskSpec`。

- 有 LLM 时，`_decompose_with_llm` 要求返回 JSON：`subtasks:[{id,description,required_role,required_functions,dependencies}]`。
- `_task_spec_from_payload` 验证子任务字段非空、id 唯一、角色属于可用角色池、依赖列表构成 DAG。
- LLM 调用异常、JSON 无法解析或验证失败时，`_fallback_decompose` 用关键词规则生成子任务，且元数据标为 `rule_fallback`。

该设计的含义是：LLM 决定“如何拆解”，但不能输出不存在的角色、环状依赖或未定义的子任务 id。

AppWorld 的子类 `AppWorldTaskDecomposer` 位于 [experiments/appworld.py](../co_evolution/experiments/appworld.py)。它额外约束：只能使用 Task Planner、API Navigator、App Executor、State Verifier；必须恰好一个 App Executor；Executor 必须依赖准备步骤；Verifier 必须依赖 Executor。LLM 失败时固定回退为 `plan -> navigate -> execute -> verify` 的安全骨架。

## 5. 角色分配和团队模板：`planning/role_assigner.py`

文件：[role_assigner.py](../co_evolution/planning/role_assigner.py)

`RoleAssigner.assign` 输入 `TaskSpec`、agent pool 和可选 `CollaborationMemory`，输出 `{subtask_id: agent_id}`。

首先产生基线方案：为每个子任务寻找同角色 agent。随后将基线与所有可用 team template 候选一起比较。

一个团队模板包含：

- `template_id` 与 `task_cluster`；
- `applicability`：任务类型、必须包含的功能、关键词、子任务数范围及角色匹配方式；
- `role_slots`：角色组成和数量；
- `preferred_agents_by_role`：每种角色的偏好 agent；
- `capability_to_roles`：将具体 required function 路由到模板中某角色；
- `status`、成功/失败任务 id 和版本证据。

`_match_template` 先检查适用条件和角色组成，`_assign_from_template` 再检查偏好 agent 是否真实存在且角色一致。评分由适用性、角色组成、偏好覆盖率、成功证据数和候选模板 probe bonus 组成。选择结果与候选比较过程存入 `last_metadata`。

重要边界：团队模板**只改变 role assignment**，不决定 DAG 顺序，也不创建 handoff。DAG 属于 decomposer/planner；handoff 属于 protocol graph。

## 6. DAG 协作规划与技能选择：`planning/planner.py`

文件：[planner.py](../co_evolution/planner.py)

`DAGPlanner.build` 输入 TaskSpec、角色分配、agent pool、skill retriever 和协作记忆，输出 `Plan`。

- `_topological_order` 根据子任务依赖生成拓扑顺序和并行层。
- 对每个子任务，调用 `retriever.select(agent, subtask)` 选择技能；没有可用技能则 `skill_id=None`，执行时回退到 agent base prompt。
- 每条已有依赖边会尝试从协作记忆的 `protocol_graph` 找到同一 `from_agent -> to_agent` 的 active protocol，或已经 probe-ready 的 candidate protocol，并写入目标 `PlanStep.handoff_protocols`。

`LLMCollaborationPlanner` 是第二处真实 LLM 调用。它得到固定的 agent assignment、每个子任务最多 3 个 skill candidates 和 active protocol，再输出每个步骤的 skill_id、依赖和 rationale。`_validate_proposal` 严格验证：

- 每个子任务出现一次；
- LLM 不能更换 agent；
- skill_id 必须来自该 agent 对该子任务的候选集合，或为 null；
- 依赖必须是无环 DAG；
- 对 AppWorld，必须保留一个 Executor，并使 Verifier 依赖 Executor。

验证失败时退回确定性 `DAGPlanner`。注意：LLM planner 可以在安全约束内微调子任务依赖，因此它可以影响 DAG；team template 本身不能。

## 7. 技能库和检索：`skills/*.py`

文件：[private_bank.py](../co_evolution/skills/private_bank.py)、[shared_bank.py](../co_evolution/skills/shared_bank.py)、[retriever.py](../co_evolution/skills/retriever.py)、[failure_bank.py](../co_evolution/skills/failure_bank.py)、[skillmaster_bank.py](../co_evolution/skills/skillmaster_bank.py)

- `PrivateSkillBank` 以 `owner_agent` 分桶；插入私有技能必须指定 owner。
- `SharedSkillBank` 保存全体 agent 可见的 seed skill 和已晋升 shared skill；写入时清除 owner。
- `FailurePatternBank` 保存从有外部反馈的失败轨迹归纳出的失败模式，但目前不参与检索或规划。
- `SkillRetriever` 实际可检索的集合是“当前 agent 的私有技能 + 所有 shared 技能”。它只允许 `status=active` 且未 deprecated/rejected 的技能；适用角色必须一致；有 `required_functions` 时，至少一个 function 必须与 `trigger` 精确重叠。排序为：相似度、owner 匹配、成功证据数。
- 相似度为 `0.6 * trigger overlap + 0.4 * token Jaccard overlap`，不是向量 embedding 检索。
- `SkillMasterBankView` 仅将内部 bank 导出为 SkillMaster 风格 JSON 视图，不改变内部生命周期。

## 8. 通用执行与工具：`execution/executor.py`、`agents/*.py`、`tools/*.py`

文件：[executor.py](../co_evolution/execution/executor.py)、[base_agent.py](../co_evolution/agents/base_agent.py)、[role_agent.py](../co_evolution/agents/role_agent.py)、[file_tools.py](../co_evolution/tools/file_tools.py)、[web_tools.py](../co_evolution/tools/web_tools.py)

通用 `Executor.run` 依序执行 `PlanStep`：读取依赖 artifact，构造上下文，调用 `RoleAgent.run`，记录 `SkillCall` 和输出 artifact。对依赖边记录 protocol event，供后续协作更新使用。

`BaseAgent._run_with_llm` 是普通角色执行时的真实 LLM 调用。prompt 包含 agent profile、子任务、required functions、所选 skill、上游上下文和特定角色指令。无 LLM 时返回可预测的 mock 文本。

`FileTool` 是上下文注入式工具，支持 txt/md/py/json/csv/docx 抽取；`WebTool` 对问题检索 Wikipedia 或 DuckDuckGo 并把结果摘要注入 Web Agent。它们目前不是模型可自由调用的函数工具，而是由特定角色在执行前取得证据文本。

## 9. AppWorld 专用执行：`execution/appworld_executor.py`

文件：[appworld_executor.py](../co_evolution/execution/appworld_executor.py)

这是当前项目最关键的环境执行模块。输入为真实 `world`、TaskSpec、Plan；输出为含环境证据的 Trajectory。

### 9.1 角色权限与预算

`ToolCapability` 为每个 plan step 生成临时 capability，并将发放/回收记录在 `trajectory.metadata.tool_capability_events`。

- Task Planner、State Verifier：无环境 API；
- API Navigator：仅 `apis.api_docs.search_api_docs`；
- App Executor：仅得到 Navigator artifact 中允许的业务 API；
- Navigator 查询文档与 Executor 执行 API 共享同一 `max_actions` 预算，实际提交到 `world.execute` 的事件才计数。

执行器禁止模型代码访问 `ground_truth`、`world.task`、文件、网络、进程和 import；AST 校验还要求一次代码块只有一个 `apis.*` 调用、参数必须 keyword-only，并且 API 在允许集合中。

### 9.2 Navigator 和 ActionContract

Navigator 至多执行两次文档查询，然后由 `_navigation_handoff` 产出 `navigator_to_executor_action_contract_v2`。契约必须含：文档 API 清单、阶段、唯一 selected API、唯一 allowlist、参数、认证与凭证来源、前置条件、期望输出、下一步和失败转移。

`_normalize_action_contract` 是契约硬校验：

- phase 只能是 `authenticate`、`execute`、`finalize`；
- allowlist 长度必须为 1，且等于 selected API；
- 普通动作必须位于 Navigator 的 documented API catalog，且属于任务允许 app；
- `finalize` 只能调用 `apis.supervisor.complete_task`；问答提交必须有非空 answer。

传统代码生成路径中，Executor 没有有效契约就停止；有契约时只能生成并执行所选 API 的单步 Python 调用。代码异常可进行有限修复，修复失败不消耗环境预算。

### 9.3 状态验证、提交与认证恢复

每次业务动作后，`_runtime_state_decision` 调用计划中实际选中的 State Verifier，要求其基于 observation 输出 `continue/finalize/stop` 和下一份契约。问答答案必须出现在环境 observation 中，防止 verifier 编造答案。

`_execute_completion_contract` 程序化生成完成调用，而不是让 Executor 自由生成；因此空答案无法提交。

传统路径检测到 401/unauthorized 时，`_recover_action_contract` 允许计划中实际选中的 Navigator 额外查询一次认证文档。若凭证来源被标记为 unavailable/unknown/missing，Executor 不会尝试猜测凭证。

### 9.4 原生 function-calling 路径与当前边界

若 LLM client 实现 `chat_with_tools`，`_run_actions` 优先进入 `_run_native_tool_actions`。它从 Navigator 返回的文档记录动态构造 OpenAI function schema；模型必须返回一个工具调用，代码验证参数名称和必填参数后才转为 `world.execute`。

这条路径的优点是模型无法在文本中虚构未注册函数，且参数会按 schema 验证。其当前实现有两个必须如实说明的边界：

1. 初始 native tool action 可在没有文本 ActionContract 时执行，只要 capability 和 Navigator 文档生成了工具 registry；ActionContract 主要作为动作审计记录和 finalization 信号。
2. native tool 分支当前没有复用传统路径的 401 恢复分支，也没有用 Verifier 产生的 `continue` contract 缩窄下一轮 native tool registry；下一轮仍由同一份文档工具集合约束。

因此，若研究结论强调“每一步都严格由唯一 ActionContract 限制”，当前实现只完整适用于传统代码路径；原生工具路径实现的是“文档派生的工具白名单 + 参数 schema 约束”。这是下一轮统一两条执行语义时应解决的点。

## 10. 评估：`evaluation/evaluator.py` 与实验专用 evaluator

文件：[evaluator.py](../co_evolution/evaluation/evaluator.py)、[experiments/appworld.py](../co_evolution/experiments/appworld.py)、[experiments/gaia.py](../co_evolution/experiments/gaia.py)、[experiments/alfworld.py](../co_evolution/experiments/alfworld.py)

基础 `Evaluator` 故意返回 `task_score=0`、`feedback_available=False`，因为“agent 输出了文本”不能等价于任务成功。它只适合没有外部真值的演示流程。

- `AppWorldAdapter.evaluate` 调用官方 `world.evaluate()`，以通过测试数/总测试数形成 score，并标记 `feedback_source=appworld_state_evaluator`。这才是 AppWorld 训练更新的可信信号。
- `GaiaAnswerEvaluator` 抽取 `FINAL ANSWER:` 并与数据集 gold answer 归一化精确匹配。
- `AlfworldOfflineEvaluator` 使用离线 memory 的记录 outcome，不执行真实 ALFWorld 环境；它是离线代理评估，不应表述为在线环境交互实验。

## 11. 技能自我经验与生命周期：`evolution/skill_*.py`、`self_experience_adapter.py`

文件：[self_experience_adapter.py](../co_evolution/evolution/self_experience_adapter.py)、[skill_proposal_builder.py](../co_evolution/evolution/skill_proposal_builder.py)、[probe_validator.py](../co_evolution/evolution/probe_validator.py)、[skill_content_editor.py](../co_evolution/evolution/skill_content_editor.py)、[skill_updater.py](../co_evolution/evolution/skill_updater.py)

技能层反思与协作层反思分离。`LLMReflectionProvider` 要求执行 agent 只反思自己的可复用技能，输出 `create/refine/retain/retire/no_update`，明确禁止讨论团队构成和 handoff。

处理链为：

```text
SkillCall + trajectory
  -> LLMReflectionProvider (structured self-experience)
  -> SelfExperienceAdapter (schema normalisation)
  -> SkillProposalBuilder (SkillEditProposal)
  -> ProbeValidator (structural validation)
  -> SkillUpdater (create/refine/retain/retire/promotion)
```

- `SelfExperienceAdapter` 拒绝不完整 candidate skill；候选技能必须有名称、适用条件、trigger、步骤化 procedure、输入输出 schema 和 guards。
- `ProbeValidator` 当前是结构验证，不是真实 holdout rollout。
- create 后先进入 private bank，状态为 `pending`；只有在有真实反馈、得分至少 0.65、无 trajectory failure 的不同任务中累计两条证据，才晋升为 active private skill。
- active private skill 的 shared promotion key 为排序后的 trigger（无 trigger 时用 name）。满足“至少两个不同 owner agent **或** 至少三个不同任务”的证据后，生成 shared skill。
- refine 先保留旧版本快照，再由 `SkillContentEditor` 以受限 patch 合并触发词、步骤和 guards；`CheapProxyProbeRunner` 只拒绝明显无变化/无信息的修改，不执行真实对照任务。
- retire 将技能设为 deprecated，从后续检索中排除；失败模式仅在 external feedback 可用且任务失败时写入 failure bank。

因此，当前没有 skill score 或 skill credit estimator；更新信号来自 agent 的结构化自我经验，并受外部评测和验证门槛约束。

## 12. 协作反思、协议图与团队记忆：`collaboration_reflection.py`、`collaboration_updater.py`

文件：[collaboration_reflection.py](../co_evolution/evolution/collaboration_reflection.py)、[collaboration_updater.py](../co_evolution/evolution/collaboration_updater.py)

`LLMCollaborationReflectionProvider` 是任务结束后的协作层 LLM 调用。它能提出两类内容：

- `ProtocolReflection`：从 agent A 到 B 的 handoff instruction 与 payload schema 更新；
- `TeamTemplateReflection`：适用条件、角色槽位、偏好 agent、能力到角色映射。

`CollaborationReflectionAdapter` 先检查提案的 JSON 类型和基本约束；`CollaborationUpdater` 再写入 memory。

- 新 protocol/template 先是 `candidate`，包含 parent id、证据任务、成功/失败任务、版本和 pending validation 状态。
- 只有 `feedback_available=True` 时才会根据真实任务结果验证候选；累计至少两次成功且没有失败，状态变为 active；一次失败即 rejected。
- 新 active protocol/template 会使其 active parent 变 deprecated。
- protocol graph 的边由 `(from_agent, to_agent)` 匹配，planner 将对应协议附到已有 dependency edge；它不会自己产生新的子任务依赖。
- role assigner 可以试用 `probe_ready` 的 candidate template，但只有 verified success 会使其变 active。

## 13. 实验运行与持久化：`experiments/*.py`、`storage/*.py`

文件：[appworld.py](../co_evolution/experiments/appworld.py)、[gaia.py](../co_evolution/experiments/gaia.py)、[alfworld.py](../co_evolution/experiments/alfworld.py)、[bank_store.py](../co_evolution/storage/bank_store.py)、[jsonl_store.py](../co_evolution/storage/jsonl_store.py)

- `AppWorldExperimentRunner.train` 在训练 split 上调用专用 rollout，任务后保存四类持久化对象：private/shared skill、failure pattern、collaboration memory。
- `evaluate` 在 dev/test split 传入 `update=False`，读取已冻结 bank，不写更新；`compare_team_templates` 对同一 dev task 以 template enabled/disabled 跑配对对照，输出 score delta 与两套 assignment metadata。
- `BankStore` 使用 JSON 保存和恢复 bank；加载时兼容旧字段，并把 `ProcedureStep` 自动由 dataclass 反序列化。
- `TrajectoryLogger`/`JsonlStore` 逐行保存 trajectory 和实验结果，便于追溯某次训练中的 prompt、artifact、环境 API 事件和更新决策。

## 14. LLM 使用位置汇总

真实 LLM 可能出现在：

1. `TaskDecomposer._decompose_with_llm`：任务分解；
2. `LLMCollaborationPlanner._propose`：受约束的 DAG/技能选择；
3. `BaseAgent._run_with_llm`：通用角色执行；
4. `AppWorldRolloutExecutor`：Navigator 文档查询生成、传统 Executor 代码生成/修复、State Verifier、401 恢复、以及 native tool call；
5. `LLMReflectionProvider`：技能自我经验；
6. `LLMCollaborationReflectionProvider`：协议和团队模板反思。

相对地，角色匹配、技能检索排序、DAG/JSON/schema/AST 校验、bank 更新、提升门槛、持久化和官方评测都由确定性 Python 逻辑完成。

## 15. 当前可验证性与尚未实现的部分

测试位于 `tests/`：覆盖 AppWorld API 白名单、预算、代码修复、native tool 参数拒绝、401 恢复、空答案拒绝、协议 envelope、技能创建/验证/复用、模板匹配与候选拒绝。当前测试套件为 26 项。

已具备的是“结构化候选 - 证据门槛 - 可检索复用 - 持久化”的技能与协作记忆闭环。尚未具备或仍是简化实现的是：

- skill 检索不是 embedding/图检索；
- `ProbeValidator` 和 `CheapProxyProbeRunner` 不是独立真实 benchmark 或 counterfactual rollout；
- failure bank 尚未反馈到 planner/retriever；
- 协作候选只在后续相似任务中验证，没有独立的专门 probe task generator；
- AppWorld native tool 路径尚未和逐步 ActionContract/401 恢复完全统一；
- 默认 evaluator 不提供可用于结论的成功信号，正式实验应依赖 AppWorld 官方评测或 GAIA gold answer。

这些边界不否定当前系统骨架，但在答辩或论文中应明确称为“已实现原型机制”和“待加强的实验/验证机制”，而非已完成的通用强化学习系统。
