"""Human-review queue and safe apply-back of resolved values.

A simple, auditable, file-backed queue (plan 3.5):

* :class:`ReviewQueue` is a JSONL of items keyed by ``(doc_id, path)`` for
  fields that reached ``needs_review``.
* A human resolves an item, which appends a ``(doc_id, path, value)`` line to a
  **separate** ``resolved-overrides.jsonl``.
* :func:`apply_overrides` merges those overrides into records **at read/report
  time** -- the original ``results.jsonl`` is never rewritten in place (safer and
  auditable). A merged field is marked ``resolved``.

Because of the field-completeness invariant upstream, an override can never
target a field that does not exist on a record.
"""

from __future__ import annotations

import csv
import json
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from io import StringIO
from pathlib import Path
from shutil import copymode
from tempfile import TemporaryDirectory
from typing import Any

from .types import EscalationStatus, RecordResult


@dataclass(frozen=True, slots=True)
class ReviewItem:
    """One field awaiting human resolution."""

    doc_id: str
    path: str
    candidates: list[Any]
    reason: str | None = None

    def to_json(self) -> str:
        row = {"doc_id": self.doc_id, "path": self.path, "candidates": self.candidates}
        if self.reason is not None:
            row["reason"] = self.reason
        return json.dumps(row)

    @classmethod
    def from_json(cls, line: str) -> ReviewItem:
        d = json.loads(line)
        return cls(
            doc_id=d["doc_id"],
            path=d["path"],
            candidates=list(d.get("candidates", [])),
            reason=d.get("reason"),
        )


@dataclass(frozen=True, slots=True)
class Override:
    """A resolved value to merge back into a record at report time."""

    doc_id: str
    path: str
    value: Any

    def to_json(self) -> str:
        return json.dumps({"doc_id": self.doc_id, "path": self.path, "value": self.value})

    @classmethod
    def from_json(cls, line: str) -> Override:
        d = json.loads(line)
        return cls(doc_id=d["doc_id"], path=d["path"], value=d["value"])


class ReviewQueue:
    """A JSONL-backed queue of fields needing human review."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def push(self, item: ReviewItem) -> None:
        """Add or replace one field without moving it in the queue."""
        self.extend([item])

    def extend(self, items: Iterable[ReviewItem]) -> None:
        """Keep the latest item per (document, field) in first-seen order."""
        queued = self._by_field()
        for item in items:
            queued[item.doc_id, item.path] = item

        # Publish the whole batch only after every item has serialized.
        target = self.path.resolve()
        with TemporaryDirectory(dir=target.parent) as directory:
            pending = Path(directory) / "queue.jsonl"
            with pending.open("w", encoding="utf-8") as fh:
                for item in queued.values():
                    fh.write(item.to_json() + "\n")
            if target.exists():
                copymode(target, pending)
            pending.replace(target)

    def _by_field(self) -> dict[tuple[str, str], ReviewItem]:
        queued: dict[tuple[str, str], ReviewItem] = {}
        if self.path.exists():
            with self.path.open(encoding="utf-8") as fh:
                for line in fh:
                    if line.strip():
                        item = ReviewItem.from_json(line)
                        queued[item.doc_id, item.path] = item
        return queued

    def load(self) -> list[ReviewItem]:
        """Read the queue, including legacy files with repeated fields."""
        return list(self._by_field().values())


_QUEUE_COLUMNS = ("doc_id", "path", "candidates")


def _candidates_cell(candidates: Sequence[Any]) -> str:
    """Join candidate values for a CSV/MD cell (JSON keeps the list)."""
    return "; ".join(str(c) for c in candidates)


def render_queue(items: Sequence[ReviewItem], fmt: str) -> str:
    """Render an unresolved review queue as ``csv``, ``json``, or ``md``.

    An empty queue is still a valid export: a header-only CSV, ``[]`` JSON, or
    a header-only Markdown table. All three formats export the same
    columns: ``doc_id``, ``path``, and ``candidates``.
    """
    if fmt == "csv":
        buf = StringIO()
        writer = csv.writer(buf)
        writer.writerow(_QUEUE_COLUMNS)
        for item in items:
            writer.writerow([item.doc_id, item.path, _candidates_cell(item.candidates)])
        return buf.getvalue()
    if fmt == "json":
        payload = [
            {"doc_id": item.doc_id, "path": item.path, "candidates": list(item.candidates)}
            for item in items
        ]
        return json.dumps(payload, indent=2) + "\n"
    if fmt == "md":
        lines = [
            "# Review queue",
            "",
            "| doc_id | path | candidates |",
            "| --- | --- | --- |",
        ]
        for item in items:
            lines.append(f"| {item.doc_id} | `{item.path}` | {_candidates_cell(item.candidates)} |")
        lines.append("")
        return "\n".join(lines)
    raise ValueError(f"unknown review export format: {fmt!r} (use csv|json|md)")


def items_for_review(records: Sequence[RecordResult]) -> list[ReviewItem]:
    """Build review items for every ``needs_review`` field across records.

    Candidates are the distinct non-missing raw values seen in the field's
    votes, preserving first-seen order for determinism.
    """
    items: list[ReviewItem] = []
    for record in records:
        for path in record.contested_paths():
            fr = record.fields[path]
            if fr.status is not EscalationStatus.NEEDS_REVIEW:
                continue
            seen: list[Any] = []
            for v in fr.votes:
                if v.missing:
                    continue
                if v.raw_value not in seen:
                    seen.append(v.raw_value)
            items.append(ReviewItem(doc_id=record.doc_id, path=path, candidates=seen))
    return items


def write_override(path: str | Path, override: Override) -> None:
    """Append a resolved override to the overrides JSONL (never rewrites results)."""
    with Path(path).open("a", encoding="utf-8") as fh:
        fh.write(override.to_json() + "\n")


def load_overrides(path: str | Path) -> list[Override]:
    """Read all overrides (empty if the file does not exist)."""
    p = Path(path)
    if not p.exists():
        return []
    return [
        Override.from_json(line)
        for line in p.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def apply_overrides(
    records: Sequence[RecordResult], overrides: Sequence[Override]
) -> list[RecordResult]:
    """Merge overrides into records at read time (returns new records).

    A matched field gets the resolved value and ``status = resolved``. The
    originals are not mutated. Later overrides for the same ``(doc_id, path)``
    win (last-write-wins), matching append-only resolution.
    """
    by_key: dict[tuple[str, str], Any] = {}
    for ov in overrides:
        by_key[(ov.doc_id, ov.path)] = ov.value

    out: list[RecordResult] = []
    for record in records:
        new_fields = dict(record.fields)
        for (doc_id, path), value in by_key.items():
            if doc_id != record.doc_id:
                continue
            if path not in new_fields:
                # Invariant guarantees this should not happen; skip defensively.
                continue  # pragma: no cover
            new_fields[path] = new_fields[path].model_copy(
                update={"value": value, "status": EscalationStatus.RESOLVED}
            )
        out.append(record.model_copy(update={"fields": new_fields}))
    return out
