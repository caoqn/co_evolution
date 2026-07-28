from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
from typing import Any


SECRET_PATTERNS = (
    re.compile(
        r"(?i)((?:access_token|password|api[_-]?key|authorization)\s*=\s*['\"])[^'\"]+(['\"])"
    ),
    re.compile(
        r'(?i)("(?:access_token|password|api[_-]?key|authorization)"\s*:\s*")[^"]+(")'
    ),
    re.compile(
        r'(?i)(\\"(?:access_token|password|api[_-]?key|authorization)\\"\s*:\s*\\")[^\\]+(\\")'
    ),
    re.compile(r"(?i)(Bearer\s+)[A-Za-z0-9._~+\-/=]+"),
)


def redact_text(value: str) -> str:
    result = value
    for pattern in SECRET_PATTERNS:
        result = pattern.sub(r"\1<redacted>\2" if pattern.groups >= 2 else r"\1<redacted>", result)
    return result


def sanitized(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            key: "<redacted>"
            if str(key).lower() in {"access_token", "password", "api_key", "authorization"}
            else sanitized(item)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [sanitized(item) for item in value]
    if isinstance(value, str):
        return redact_text(value)
    return value


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def json_block(value: Any) -> str:
    return "```json\n" + json.dumps(sanitized(value), ensure_ascii=False, indent=2) + "\n```"


def text_block(value: Any) -> str:
    return "```text\n" + redact_text(str(value)) + "\n```"


def trajectory_report(
    task_id: str,
    trajectory: dict[str, Any],
    result: dict[str, Any],
) -> str:
    lines = [
        f"# AppWorld 完整运行轨迹：{task_id}",
        "",
        "## 1. 任务结果",
        "",
        f"- 官方得分：`{result.get('task_score')}`",
        f"- 环境标记完成：`{result.get('task_completed')}`",
        f"- 环境事件数：`{len(trajectory.get('environment_events', []))}`",
        f"- Handoff observation 数：`{len(trajectory.get('handoff_observations', []))}`",
        f"- Protocol event 数：`{len(trajectory.get('protocol_events', []))}`",
        "",
        "### 官方 AppWorld report",
        "",
        json_block(result.get("appworld_report", {})),
        "",
        "### Agent assignment",
        "",
        json_block(result.get("assignment_metadata", {})),
        "",
        "## 2. Agent / Skill 执行链",
        "",
    ]
    for index, call in enumerate(trajectory.get("skill_calls", []), start=1):
        lines.extend(
            [
                f"### 2.{index} {call.get('agent_id')} / {call.get('subtask_id')}",
                "",
                f"- Skill ID：`{call.get('skill_id')}`",
                f"- Timestamp：`{call.get('timestamp')}`",
                "",
                "#### 完整输入",
                "",
                text_block(call.get("input_text", "")),
                "",
                "#### 完整输出",
                "",
                text_block(call.get("output_text", "")),
                "",
            ]
        )
    lines.extend(["## 3. Agent messages", "", json_block(trajectory.get("messages", [])), ""])
    lines.extend(["## 4. Artifacts", "", json_block(trajectory.get("artifacts", {})), ""])
    lines.extend(["## 5. 环境动作", ""])
    for index, event in enumerate(trajectory.get("environment_events", []), start=1):
        lines.extend([f"### 5.{index} Environment event", "", json_block(event), ""])
    lines.extend(
        [
            "## 6. Handoff observations",
            "",
            json_block(trajectory.get("handoff_observations", [])),
            "",
            "## 7. Protocol events",
            "",
            json_block(trajectory.get("protocol_events", [])),
            "",
            "## 8. Downstream usage",
            "",
            json_block(trajectory.get("downstream_usage", {})),
            "",
            "## 9. 失败与最终结果",
            "",
            "### Failures",
            "",
            json_block(trajectory.get("failures", [])),
            "",
            "### Final result",
            "",
            text_block(trajectory.get("final_result", "")),
            "",
            "## 10. Collaboration reflection",
            "",
            json_block(trajectory.get("metadata", {}).get("collaboration_reflection", {})),
            "",
            "## 11. Skill evolution",
            "",
            json_block(trajectory.get("metadata", {}).get("skill_evolution", {})),
            "",
            "## 12. 其他运行元数据",
            "",
            json_block(
                {
                    key: value
                    for key, value in trajectory.get("metadata", {}).items()
                    if key not in {"collaboration_reflection", "skill_evolution"}
                }
            ),
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Export sanitized, readable AppWorld trajectories.")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--task-ids", nargs="+", required=True)
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    trajectories = {
        row["task_id"]: row
        for row in load_jsonl(run_dir / "trajectories" / "trajectories.jsonl")
    }
    results = {row["task_id"]: row for row in load_jsonl(run_dir / "train_results.jsonl")}
    missing = [task_id for task_id in args.task_ids if task_id not in trajectories or task_id not in results]
    if missing:
        raise ValueError(f"Missing task ids: {', '.join(missing)}")

    index_lines = ["# AppWorld 完整轨迹样例", ""]
    for task_id in args.task_ids:
        filename = f"trajectory_{task_id}.md"
        report = trajectory_report(task_id, trajectories[task_id], results[task_id])
        (output_dir / filename).write_text(report, encoding="utf-8")
        index_lines.append(
            f"- [{task_id}]({filename})：score={results[task_id].get('task_score')}, "
            f"completed={results[task_id].get('task_completed')}"
        )
    (output_dir / "README.md").write_text("\n".join(index_lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
