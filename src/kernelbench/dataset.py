"""Discover pinned task sources without importing or executing the models."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path


class TaskInventoryError(ValueError):
    """Task sources do not match the declared inventory."""


@dataclass(frozen=True)
class Task:
    level: int
    problem_id: int
    path: Path
    source_sha256: str
    reference_status: str

    def read_source(self) -> str:
        data = self.path.read_bytes()
        if hashlib.sha256(data).hexdigest() != self.source_sha256:
            raise TaskInventoryError(f"Source hash mismatch: L{self.level}/P{self.problem_id}")
        return data.decode("utf-8")


def list_tasks(root: str | Path, level: int | None = None) -> tuple[Task, ...]:
    """Read an inventory from an explicit checkout root, checking every source.

    No device allocation or task execution occurs. Relocated checkouts work
    without depending on the colleague's source directories.
    """
    root = Path(root).resolve()
    manifest = json.loads((root / "docs/task_manifest.json").read_text(encoding="utf-8"))
    tasks = []
    seen = set()
    for entry in manifest["tasks"]:
        key = (entry["level"], entry["problem_id"])
        if key in seen:
            raise TaskInventoryError(f"Duplicate task: {key}")
        seen.add(key)
        path = (root / entry["path"]).resolve()
        if not path.is_relative_to(root):
            raise TaskInventoryError(f"Task path escapes checkout: {entry['path']}")
        task = Task(*key, path, entry["source_sha256"], entry["reference_status"])
        try:
            task.read_source()
        except FileNotFoundError as exc:
            raise TaskInventoryError(f"Missing source: L{key[0]}/P{key[1]}") from exc
        if level is None or task.level == level:
            tasks.append(task)
    return tuple(sorted(tasks, key=lambda task: (task.level, task.problem_id)))


def get_task(root: str | Path, level: int, problem_id: int) -> Task:
    for task in list_tasks(root, level):
        if task.problem_id == problem_id:
            return task
    raise TaskInventoryError(f"Unknown task: L{level}/P{problem_id}")
