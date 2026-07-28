# Evolution

Evolution is a research prototype for joint evolution of reusable agent skills and
multi-agent collaboration experience. It implements a complete training loop from
LLM task decomposition and DAG planning to environment-grounded evaluation,
structured reflection, skill lifecycle management, protocol-graph updates, and
task-conditioned team-template selection.

The Python package remains named `co_evolution`; the repository is named
`evolution`.

## What Is Implemented

- **LLM task decomposition** with schema validation and deterministic fallback.
- **Role assignment** using task requirements, agent capabilities, historical
  performance, team-template priors, and controlled exploration.
- **DAG collaboration planning** that binds each subtask to an agent, a retrieved
  skill, dependencies, and handoff protocols.
- **Skill retrieval** from private and shared banks, filtered by owner, role,
  lifecycle status, and task relevance.
- **Structured skill evolution**:
  `trajectory -> agent reflection -> normalized experience -> Skill Builder ->
  candidate validation -> private bank`.
- **Candidate skill probing** before activation. Failed tasks never become success
  evidence.
- **Protocol graph evolution** for directed `agent -> agent` handoff guidance.
- **Team-template evolution** with task applicability, role slots, preferred
  agents, historical evidence, and exploration.
- **Persistent banks and trajectories** with resumable AppWorld workers.
- **Frozen evaluation mode**: training updates banks; test runs retrieve from
  frozen banks without evolution.

## System Flow

```mermaid
flowchart TD
    A["Natural-language task"] --> B["LLM Task Decomposer"]
    B --> C["TaskSpec with subtask DAG"]
    C --> D["Role Assigner"]
    T["Team-template bank"] --> D
    D --> E["Agent assignment"]
    E --> F["Skill retrieval"]
    S["Private and shared skill banks"] --> F
    F --> G["LLM collaboration planner"]
    H["Protocol graph"] --> G
    G --> I["Executable DAG plan"]
    I --> J["Multi-agent executor"]
    J --> K["Trajectory and artifacts"]
    K --> L["Benchmark evaluator"]
    L --> M["Outcome attribution"]
    M --> N["Agent skill reflection"]
    N --> O["Skill Builder and validator"]
    O --> S
    M --> P["Collaboration reflection"]
    P --> H
    P --> T
```

Role assignment and planning are deliberately separate. Team templates decide
which agents fill required roles. The planner decides the dependency graph,
skill binding, and handoff protocol for the selected agents.

## Repository Layout

```text
evolution/
|-- co_evolution/
|   |-- agents/          # coordinator and role-agent runtime
|   |-- evaluation/      # generic evaluator interface
|   |-- evolution/       # reflection, builders, validation, lifecycle updates
|   |-- execution/       # generic and AppWorld executors
|   |-- experiments/     # GAIA, ALFWorld-offline, and AppWorld adapters
|   |-- llm/             # OpenAI-compatible, DeepSeek, Qwen, and mock clients
|   |-- planning/        # task decomposition, role assignment, DAG planning
|   |-- skills/          # private/shared/failure banks and retrieval
|   |-- storage/         # atomic bank snapshots and JSONL trajectories
|   `-- schemas.py       # typed cross-module contracts
|-- docs/                # detailed Chinese code guide
|-- scripts/             # runnable benchmark entry points
|-- tests/               # 114 unit and integration tests
|-- pyproject.toml
`-- README.md
```

## Installation

Python 3.10 or newer is required.

```bash
git clone <your-repository-url>
cd evolution
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e ".[dev]"
```

The core framework uses only the Python standard library. AppWorld is an optional
external benchmark and must be installed separately.

## LLM Configuration

No API key is committed. Create a local configuration from the example:

```bash
cp co_evolution/configs/local_llm_config.example.json \
   co_evolution/configs/local_llm_config.json
```

Then edit `local_llm_config.json` locally:

```json
{
  "provider": "deepseek",
  "deepseek": {
    "api_key": "YOUR_API_KEY",
    "model": "deepseek-chat",
    "base_url": "https://api.deepseek.com",
    "timeout": 120,
    "max_retries": 1,
    "max_finalization_attempts": 1
  }
}
```

The file is ignored by Git. Environment variables are also supported; see
[`co_evolution/configs/LLM_CONFIG.md`](co_evolution/configs/LLM_CONFIG.md).

## Quick Start

Run the dependency-free mock demo:

```bash
python scripts/run_demo.py
```

Run the complete test suite:

```bash
pytest
```

## AppWorld

Install AppWorld and its data according to the benchmark's official instructions.
Assuming the runtime is available at `/path/to/appworld_runtime`, run a small,
resumable training pilot with skill updates enabled:

```bash
python -m co_evolution.experiments.run_appworld_resilient_train \
  --appworld-root /path/to/appworld_runtime \
  --output-dir runs/appworld_pilot \
  --bank-dir runs/appworld_pilot/banks \
  --max-actions 12 \
  --max-tasks 5
```

Run the full train/dev/test controller:

```bash
python -m co_evolution.experiments.run_appworld_full \
  --appworld-root /path/to/appworld_runtime \
  --output-dir runs/appworld_full \
  --bank-dir runs/appworld_full/banks
```

AppWorld execution uses role-scoped temporary capabilities, documented API
allowlists, action contracts, a shared action budget, runtime state verification,
credential handles, and guarded finalization. Ground truth is never inserted into
an LLM prompt.

## GAIA

Place GAIA JSON files under `data/gaia/`, for example:

```text
data/gaia/level_1_train_20.json
data/gaia/level_1_test_20.json
```

Optional role prompts can be placed under `data/agents/gaia/<agent>/prompt.md`.

```bash
python scripts/run_gaia_train.py --levels 1 --limit 5 --real-llm
python scripts/run_gaia_test.py --levels 1 --limit 5 --real-llm
```

Use `--data-root` and `--agent-pool-root` when these files live elsewhere.

## ALFWorld Offline Memory Experiment

The included ALFWorld adapter consumes offline trajectory-memory JSON; it is not
an online ALFWorld environment executor. Place the memory file at:

```text
data/alfworld/generated_memories.json
```

Optional seed skills can be placed at `data/alfworld/seed_skills.json`.

```bash
python scripts/run_alfworld_train.py --limit 5 --real-llm
python scripts/run_alfworld_test.py --limit 5 --real-llm
```

Use `--data-path` to select another offline memory file.

## Evolution Semantics

### Skill lifecycle

1. Every executed `SkillCall` can trigger an agent-local reflection attempt.
2. Reflections are normalized into evidence-grounded reusable experience.
3. A separate Skill Builder produces a strict `propose`, `refine`, or `keep`
   decision and a normalized skill payload.
4. Structural and proxy validation may reject the proposal.
5. A created skill enters its owner's private bank as `pending`.
6. Training may select a relevant pending skill for a bounded candidate probe.
7. Two successful task-supported probes activate it; three valid failed probes
   reject it. Infrastructure failures are inconclusive.
8. Repeated cross-agent or cross-task evidence can promote an active private
   skill into the shared bank.

### Protocol graph

Handoff rules are directed graph edges. An edge stores source and destination
agents, artifact expectations, payload guidance, applicability, evidence, and
status. The planner attaches matching edges to dependency links as soft protocol
instructions. The current implementation does not enforce a fully typed runtime
message bus.

### Team templates

A template stores a stable ID, task cluster, applicability conditions, role slots,
capability-to-role mappings, preferred agents, and evidence. During role
assignment, applicable templates compete with fallback assignment using task
match, historical performance, and exploration metadata. Templates do not define
the DAG and do not replace the planner.

## Persistent Outputs

Training runs write the following under the selected output and bank directories:

- `private_skills.json`: owner-specific pending and active skills;
- `shared_skills.json`: globally reusable skills;
- `failure_patterns.json`: externally supported failure patterns;
- `collaboration_memory.json`: protocol graph and team templates;
- `trajectories.jsonl`: agent calls, artifacts, events, and evolution metadata;
- `train_results.jsonl` / `test_results.jsonl`: benchmark summaries.

All generated outputs are ignored by Git by default.

## Current Research Limitations

- Skill similarity is lexical/trigger based, not embedding-based semantic search.
- Candidate validation uses structural checks and cheap proxy validation before
  online reuse; it is not a controlled counterfactual rollout.
- Protocols currently guide communication through plan context rather than a hard
  typed transport layer.
- Team-template quality requires enough diverse tasks for fair attribution.
- The ALFWorld adapter is an offline proxy, while AppWorld is the current
  environment-grounded benchmark integration.
- A recent five-task AppWorld pilot exercised creation and failed candidate probes,
  but produced no activated skill. It verifies the lifecycle plumbing, not method
  effectiveness.

See [`docs/CODE_GUIDE.zh-CN.md`](docs/CODE_GUIDE.zh-CN.md) for a module-by-module
Chinese code walkthrough.

## Before Publishing

Run these checks before pushing:

```bash
pytest
git status --short
git grep -n -i -E 'api[_-]?key.*(sk-|secret)|bearer [a-z0-9]'
```

Do not commit benchmark datasets, model outputs, API keys, local bank snapshots,
or third-party source trees unless their licenses explicitly allow redistribution.
