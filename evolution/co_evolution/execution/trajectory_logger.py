from __future__ import annotations

from co_evolution.schemas import Trajectory
from co_evolution.storage.jsonl_store import JsonlStore


class TrajectoryLogger:
    def __init__(self, store: JsonlStore) -> None:
        self.store = store

    def log(self, trajectory: Trajectory) -> None:
        self.store.append(trajectory)
