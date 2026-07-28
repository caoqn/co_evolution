from __future__ import annotations

import argparse
import json
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from co_evolution.experiments.appworld import AppWorldExperimentRunner
from co_evolution.storage.jsonl_store import JsonlStore


def completed_task_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    return {str(row["task_id"]) for row in JsonlStore(path).load_all() if row.get("task_id")}


def append_progress(path: Path, message: str) -> None:
    timestamp = datetime.now(timezone.utc).isoformat()
    with path.open("a", encoding="utf-8") as file:
        file.write(f"{timestamp} {message}\n")


def append_failure(store: JsonlStore, *, stage: str, task_id: str, exc: Exception) -> None:
    store.append(
        {
            "stage": stage,
            "task_id": task_id,
            "error_type": type(exc).__name__,
            "error": str(exc),
            "traceback": traceback.format_exc(),
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
    )


def run_split(
    runner: AppWorldExperimentRunner,
    *,
    split: str,
    update: bool,
    use_team_templates: bool,
    progress_path: Path,
    failure_store: JsonlStore,
) -> None:
    output_path = runner.output_dir / f"{split}_results.jsonl"
    legacy_done = completed_task_ids(output_path)
    task_ids = runner.adapter.load_task_ids(split)
    pipeline = runner.build_pipeline()
    committed = {
        task_id
        for task_id in task_ids
        if runner.committed_result(split, task_id, update=update) is not None
    }
    append_progress(progress_path, f"stage={split} total={len(task_ids)} already_complete={len(committed)}")

    for index, task_id in enumerate(task_ids, start=1):
        recovered = runner.committed_result(split, task_id, update=update)
        if recovered is not None:
            runner._write_row_once(f"{split}_results.jsonl", recovered)
            continue
        if not update and task_id in legacy_done:
            legacy_row = next(
                (
                    row
                    for row in JsonlStore(output_path).load_all()
                    if str(row.get("task_id")) == task_id
                ),
                None,
            )
            if legacy_row:
                runner.task_commits.commit(split, task_id, legacy_row)
                continue
        append_progress(progress_path, f"stage={split} task={task_id} index={index}/{len(task_ids)} start")
        try:
            result = runner._run_one(
                pipeline,
                task_id,
                update=update,
                use_team_templates=use_team_templates,
                run_label=split,
            )
            row = runner._result_row(task_id, split, result)
            if update:
                runner.bank_store.save(
                    private_bank=pipeline.private_bank,
                    shared_bank=pipeline.shared_bank,
                    failure_bank=pipeline.failure_bank,
                    collaboration_updater=pipeline.collaboration_updater,
                    transaction_id=runner.transaction_id(split, task_id),
                    metadata={"result_row": row, "split": split, "task_id": task_id},
                )
            runner.task_commits.commit(split, task_id, row)
            runner._write_row_once(f"{split}_results.jsonl", row)
            append_progress(progress_path, f"stage={split} task={task_id} complete")
        except Exception as exc:  # Keep the long experiment moving after an isolated failure.
            append_failure(failure_store, stage=split, task_id=task_id, exc=exc)
            append_progress(progress_path, f"stage={split} task={task_id} failed={type(exc).__name__}")
            if update:
                pipeline = runner.build_pipeline()


def run_template_comparison(
    runner: AppWorldExperimentRunner,
    *,
    progress_path: Path,
    failure_store: JsonlStore,
) -> None:
    output_path = runner.output_dir / "dev_team_template_ab.jsonl"
    done = completed_task_ids(output_path)
    task_ids = runner.adapter.load_task_ids("dev")
    pipeline = runner.build_pipeline()
    append_progress(progress_path, f"stage=dev_template_ab total={len(task_ids)} already_complete={len(done)}")

    for index, task_id in enumerate(task_ids, start=1):
        if task_id in done:
            continue
        append_progress(progress_path, f"stage=dev_template_ab task={task_id} index={index}/{len(task_ids)} start")
        try:
            templated = runner._run_one(pipeline, task_id, False, True, run_label="template")
            fallback = runner._run_one(pipeline, task_id, False, False, run_label="fallback")
            template_score = float(templated["evaluation"].task_score)
            fallback_score = float(fallback["evaluation"].task_score)
            runner._write_rows(
                "dev_team_template_ab.jsonl",
                [
                    {
                        "split": "dev",
                        "task_id": task_id,
                        "template_score": template_score,
                        "fallback_score": fallback_score,
                        "score_delta": template_score - fallback_score,
                        "template_win": template_score > fallback_score,
                        "template_assignment": templated["assignment_metadata"],
                        "fallback_assignment": fallback["assignment_metadata"],
                    }
                ],
            )
            append_progress(progress_path, f"stage=dev_template_ab task={task_id} complete")
        except Exception as exc:  # Preserve the remaining paired tasks after one pair fails.
            append_failure(failure_store, stage="dev_template_ab", task_id=task_id, exc=exc)
            append_progress(progress_path, f"stage=dev_template_ab task={task_id} failed={type(exc).__name__}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the resumable full AppWorld co-evolution experiment.")
    parser.add_argument("--appworld-root", required=True)
    parser.add_argument("--output-dir", default="runs/appworld_full")
    parser.add_argument("--bank-dir", default="runs/appworld_full/banks")
    parser.add_argument("--max-actions", type=int, default=12)
    parser.add_argument("--skip-challenge", action="store_true")
    args = parser.parse_args()

    runner = AppWorldExperimentRunner(
        appworld_root=args.appworld_root,
        output_dir=args.output_dir,
        bank_dir=args.bank_dir,
        experiment_name="co_evolution_appworld_full",
        max_actions=args.max_actions,
    )
    progress_path = runner.output_dir / "progress.log"
    failure_store = JsonlStore(runner.output_dir / "failures.jsonl")
    append_progress(progress_path, "full_experiment_start")

    run_split(
        runner,
        split="train",
        update=True,
        use_team_templates=True,
        progress_path=progress_path,
        failure_store=failure_store,
    )
    run_split(
        runner,
        split="dev",
        update=False,
        use_team_templates=True,
        progress_path=progress_path,
        failure_store=failure_store,
    )
    run_template_comparison(runner, progress_path=progress_path, failure_store=failure_store)
    run_split(
        runner,
        split="test_normal",
        update=False,
        use_team_templates=True,
        progress_path=progress_path,
        failure_store=failure_store,
    )
    if not args.skip_challenge:
        run_split(
            runner,
            split="test_challenge",
            update=False,
            use_team_templates=True,
            progress_path=progress_path,
            failure_store=failure_store,
        )
    append_progress(progress_path, "full_experiment_complete")


if __name__ == "__main__":
    main()
