from __future__ import annotations

import json
import os
from dataclasses import asdict
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
import re
from typing import Any
from uuid import uuid4

from co_evolution.evolution.collaboration_updater import CollaborationUpdater
from co_evolution.schemas import CollaborationMemory, Skill
from co_evolution.skills.failure_bank import FailurePatternBank
from co_evolution.skills.private_bank import PrivateSkillBank
from co_evolution.skills.shared_bank import SharedSkillBank


class BankStore:
    """Persistent store for skill banks and collaboration memory."""

    SCHEMA_VERSION = 2

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    @property
    def private_path(self) -> Path:
        return self.root / "private_skills.json"

    @property
    def shared_path(self) -> Path:
        return self.root / "shared_skills.json"

    @property
    def failure_path(self) -> Path:
        return self.root / "failure_patterns.json"

    @property
    def collaboration_path(self) -> Path:
        return self.root / "collaboration_memory.json"

    @property
    def checkpoint_root(self) -> Path:
        return self.root / ".checkpoints"

    @property
    def current_path(self) -> Path:
        return self.root / "CURRENT"

    def save(
        self,
        *,
        private_bank: PrivateSkillBank,
        shared_bank: SharedSkillBank,
        failure_bank: FailurePatternBank,
        collaboration_updater: CollaborationUpdater,
        transaction_id: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> str:
        payloads = {
            self.private_path.name: [asdict(skill) for skill in private_bank.all_skills()],
            self.shared_path.name: [asdict(skill) for skill in shared_bank.list_all()],
            self.failure_path.name: [asdict(skill) for skill in failure_bank.list_all()],
            self.collaboration_path.name: {
                key: asdict(value) for key, value in collaboration_updater.memories.items()
            },
        }
        checkpoint_id = self._checkpoint_id(transaction_id)
        checkpoint_path = self.checkpoint_root / checkpoint_id
        if checkpoint_path.exists():
            if not self._valid_checkpoint(checkpoint_path):
                raise ValueError(f"Existing checkpoint is invalid: {checkpoint_path}")
            return checkpoint_id
        else:
            self._write_checkpoint(
                checkpoint_path,
                checkpoint_id,
                transaction_id,
                payloads,
                metadata or {},
            )
        self._write_text_atomic(self.current_path, checkpoint_id + "\n")
        for filename, payload in payloads.items():
            self._write_json(self.root / filename, payload)
        return checkpoint_id

    def load(
        self,
        *,
        private_bank: PrivateSkillBank,
        shared_bank: SharedSkillBank,
        failure_bank: FailurePatternBank,
        collaboration_updater: CollaborationUpdater,
        keep_seed_shared: bool = True,
    ) -> None:
        private_bank.clear()
        failure_bank.clear()
        if not keep_seed_shared:
            shared_bank.clear()

        paths = self._load_paths()
        for payload in self._read_json(paths["private_skills.json"], []):
            private_bank.add(Skill(**self._skill_payload(payload)))
        for payload in self._read_json(paths["shared_skills.json"], []):
            skill = Skill(**self._skill_payload(payload))
            if not shared_bank.has(skill.id):
                shared_bank.add(skill)
        for payload in self._read_json(paths["failure_patterns.json"], []):
            failure_bank.add(Skill(**self._skill_payload(payload)))

        collaboration_updater.memories.clear()
        for key, payload in self._read_json(paths["collaboration_memory.json"], {}).items():
            collaboration_updater.memories[key] = CollaborationMemory(**self._collaboration_payload(payload))

    def exists(self) -> bool:
        return self._latest_valid_checkpoint() is not None or any(path.exists() for path in [
            self.private_path,
            self.shared_path,
            self.failure_path,
            self.collaboration_path,
        ])

    def has_transaction(self, transaction_id: str) -> bool:
        return self._transaction_checkpoint(transaction_id) is not None

    def transaction_metadata(self, transaction_id: str) -> dict[str, Any]:
        checkpoint = self._transaction_checkpoint(transaction_id)
        if checkpoint is None:
            return {}
        manifest = self._read_json(checkpoint / "manifest.json", {})
        metadata = manifest.get("metadata", {}) if isinstance(manifest, dict) else {}
        return dict(metadata) if isinstance(metadata, dict) else {}

    def _write_json(self, path: Path, payload: Any) -> None:
        self._write_text_atomic(
            path,
            json.dumps(payload, ensure_ascii=False, indent=2),
        )

    def _read_json(self, path: Path, default: Any) -> Any:
        if not path.exists():
            return default
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid bank JSON at {path}: {exc}") from exc

    def _write_checkpoint(
        self,
        checkpoint_path: Path,
        checkpoint_id: str,
        transaction_id: str | None,
        payloads: dict[str, Any],
        metadata: dict[str, Any],
    ) -> None:
        self.checkpoint_root.mkdir(parents=True, exist_ok=True)
        temporary = self.checkpoint_root / f".{checkpoint_id}.tmp-{uuid4().hex[:8]}"
        temporary.mkdir()
        hashes: dict[str, str] = {}
        try:
            for filename, payload in payloads.items():
                content = json.dumps(payload, ensure_ascii=False, indent=2)
                self._write_text_fsynced(temporary / filename, content)
                hashes[filename] = sha256(content.encode("utf-8")).hexdigest()
            manifest = {
                "schema_version": self.SCHEMA_VERSION,
                "checkpoint_id": checkpoint_id,
                "transaction_id": transaction_id,
                "created_at": datetime.now(timezone.utc).isoformat(),
                "files": hashes,
                "metadata": metadata,
            }
            self._write_text_fsynced(
                temporary / "manifest.json",
                json.dumps(manifest, ensure_ascii=False, indent=2),
            )
            self._fsync_directory(temporary)
            os.replace(temporary, checkpoint_path)
            self._fsync_directory(self.checkpoint_root)
        finally:
            if temporary.exists():
                for child in temporary.iterdir():
                    child.unlink()
                temporary.rmdir()

    def _load_paths(self) -> dict[str, Path]:
        checkpoint = self._latest_valid_checkpoint()
        if checkpoint is not None:
            return {filename: checkpoint / filename for filename in self._bank_filenames()}
        return {
            self.private_path.name: self.private_path,
            self.shared_path.name: self.shared_path,
            self.failure_path.name: self.failure_path,
            self.collaboration_path.name: self.collaboration_path,
        }

    def _latest_valid_checkpoint(self) -> Path | None:
        candidates: list[Path] = []
        if self.current_path.exists():
            current = self.current_path.read_text(encoding="utf-8").strip()
            if current:
                candidates.append(self.checkpoint_root / current)
        if self.checkpoint_root.exists():
            candidates.extend(
                sorted(
                    (path for path in self.checkpoint_root.iterdir() if path.is_dir() and not path.name.startswith(".")),
                    key=lambda path: path.stat().st_mtime,
                    reverse=True,
                )
            )
        seen: set[Path] = set()
        for candidate in candidates:
            if candidate not in seen and self._valid_checkpoint(candidate):
                return candidate
            seen.add(candidate)
        return None

    def _valid_checkpoint(self, path: Path) -> bool:
        manifest_path = path / "manifest.json"
        if not manifest_path.exists():
            return False
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return False
        if manifest.get("schema_version") != self.SCHEMA_VERSION:
            return False
        hashes = manifest.get("files", {})
        if not isinstance(hashes, dict) or set(hashes) != set(self._bank_filenames()):
            return False
        for filename, expected in hashes.items():
            file_path = path / filename
            if not file_path.exists():
                return False
            if sha256(file_path.read_bytes()).hexdigest() != expected:
                return False
        return True

    def _transaction_checkpoint(self, transaction_id: str) -> Path | None:
        path = self.checkpoint_root / self._checkpoint_id(transaction_id)
        return path if self._valid_checkpoint(path) else None

    def _checkpoint_id(self, transaction_id: str | None) -> str:
        if transaction_id:
            slug = re.sub(r"[^a-zA-Z0-9_.-]+", "_", transaction_id).strip("_")[:80]
            digest = sha256(transaction_id.encode("utf-8")).hexdigest()[:10]
            return f"txn_{slug or 'task'}_{digest}"
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        return f"checkpoint_{timestamp}_{uuid4().hex[:8]}"

    def _bank_filenames(self) -> tuple[str, ...]:
        return (
            "private_skills.json",
            "shared_skills.json",
            "failure_patterns.json",
            "collaboration_memory.json",
        )

    def _write_text_atomic(self, path: Path, content: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(f".{path.name}.tmp-{uuid4().hex[:8]}")
        try:
            self._write_text_fsynced(temporary, content)
            os.replace(temporary, path)
            self._fsync_directory(path.parent)
        finally:
            if temporary.exists():
                temporary.unlink()

    def _write_text_fsynced(self, path: Path, content: str) -> None:
        with path.open("w", encoding="utf-8") as file:
            file.write(content)
            file.flush()
            os.fsync(file.fileno())

    def _fsync_directory(self, path: Path) -> None:
        descriptor = os.open(path, os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)

    def _skill_payload(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Accept banks written before utility scores were removed."""
        normalized = dict(payload)
        normalized.pop("utility_score", None)
        return normalized

    def _collaboration_payload(self, payload: dict[str, Any]) -> dict[str, Any]:
        normalized = dict(payload)
        metadata = dict(normalized.get("metadata", {}))
        legacy_agents = normalized.pop("team_template", [])
        legacy_rules = normalized.pop("handoff_rules", [])
        normalized.pop("success_rate", None)
        normalized.pop("reuse_count", None)
        if legacy_agents and "team_templates" not in metadata:
            metadata["team_templates"] = [
                {
                    "template_id": "legacy_template",
                    "agent_ids": legacy_agents,
                    "status": "candidate",
                    "successful_task_ids": [],
                    "failed_task_ids": [],
                }
            ]
        if legacy_rules and "protocol_graph" not in metadata:
            metadata["protocol_graph"] = {}
        normalized["metadata"] = metadata
        return {"task_type": normalized.get("task_type", "general"), "metadata": normalized["metadata"]}
