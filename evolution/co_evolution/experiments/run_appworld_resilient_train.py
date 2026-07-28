from __future__ import annotations

import argparse
import subprocess
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path

from co_evolution.experiments.appworld import AppWorldExperimentRunner
from co_evolution.storage.jsonl_store import JsonlStore


def append_progress(path: Path, message: str) -> None:
    with path.open("a", encoding="utf-8") as file:
        file.write(f"{datetime.now(timezone.utc).isoformat()} {message}\n")


def completed_task_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    return {str(row["task_id"]) for row in JsonlStore(path).load_all() if row.get("task_id")}


def run_worker(args: argparse.Namespace) -> None:
    runner = AppWorldExperimentRunner(
        appworld_root=args.appworld_root,
        output_dir=args.output_dir,
        bank_dir=args.bank_dir,
        experiment_name=args.experiment_name,
        max_actions=args.max_actions,
    )
    runner.train(task_ids=[args.worker_task])


def run_parent(args: argparse.Namespace) -> None:
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    results_path = output_dir / "train_results.jsonl"
    failures = JsonlStore(output_dir / "failures.jsonl")
    progress_path = output_dir / "progress.log"
    task_ids = (
        list(args.task_ids)
        if args.task_ids
        else Path(args.appworld_root, "data", "datasets", "train.txt")
        .read_text(encoding="utf-8")
        .splitlines()
    )
    completed = completed_task_ids(results_path)
    remaining = [task_id for task_id in task_ids if task_id not in completed]
    if args.max_tasks is not None:
        remaining = remaining[: args.max_tasks]
    append_progress(progress_path, f"stage=resilient_train remaining={len(remaining)} completed={len(completed)}")

    for index, task_id in enumerate(remaining, start=1):
        append_progress(progress_path, f"stage=resilient_train task={task_id} index={index}/{len(remaining)} start")
        command = [
            sys.executable,
            "-m",
            "co_evolution.experiments.run_appworld_resilient_train",
            "--worker-task",
            task_id,
            "--appworld-root",
            args.appworld_root,
            "--output-dir",
            args.output_dir,
            "--bank-dir",
            args.bank_dir,
            "--experiment-name",
            args.experiment_name,
            "--max-actions",
            str(args.max_actions),
        ]
        try:
            child = subprocess.run(command, capture_output=True, text=True, check=False)
        except Exception as exc:
            failures.append(
                {"stage": "resilient_train", "task_id": task_id, "error_type": type(exc).__name__, "error": str(exc), "traceback": traceback.format_exc()}
            )
            append_progress(progress_path, f"stage=resilient_train task={task_id} launch_failed={type(exc).__name__}")
            continue

        if task_id in completed_task_ids(results_path):
            append_progress(progress_path, f"stage=resilient_train task={task_id} complete")
            continue
        failures.append(
            {
                "stage": "resilient_train",
                "task_id": task_id,
                "error_type": "WorkerExit",
                "error": f"worker returncode={child.returncode}; no result row was written",
                "stderr_tail": child.stderr[-2000:],
            }
        )
        append_progress(progress_path, f"stage=resilient_train task={task_id} missing_result returncode={child.returncode}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run AppWorld train tasks in isolated, resumable worker processes.")
    parser.add_argument("--appworld-root", required=True)
    parser.add_argument("--output-dir", default="runs/appworld_full")
    parser.add_argument("--bank-dir", default="runs/appworld_full/banks")
    parser.add_argument("--experiment-name", default="co_evolution_appworld_full")
    parser.add_argument("--max-actions", type=int, default=12)
    parser.add_argument("--max-tasks", type=int)
    parser.add_argument("--task-ids", nargs="*", help="Optional explicit ordered task ids for a diverse pilot.")
    parser.add_argument("--worker-task")
    args = parser.parse_args()
    if args.worker_task:
        run_worker(args)
    else:
        run_parent(args)


if __name__ == "__main__":
    main()
