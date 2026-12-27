"""
Revien Mem0 Importer — one ImportUnit per memory, ready for
revien.importers.base.run_import.

What it reads: the JSON that Mem0's own ``get_all()`` returns, saved to a
file. Mem0 has no ready-made backup file. Its "memory export" job fills a
schema YOU write (a person's name, their job, ...), so the result carries no
memory text, id or date to rely on and is refused here. Checked against
mem0ai 2.2.1 / 1.0.11 and docs.mem0.ai (December 2026):

    open source  {"results": [{id, memory, hash, created_at, updated_at,
                 user_id?, agent_id?, run_id?, actor_id?, role?,
                 attributed_to?, expiration_date?, metadata?}]}
                 (1.x adds "relations" when a graph store is on)
    platform     {"count", "next", "previous", "results": [{id, memory,
                 user_id, agent_id, app_id, session_id, metadata, categories,
                 created_at, updated_at, expiration_date, replaced_by, ...}]}

A bare list of memories, or a list of saved platform pages, works too.

Dates: ``updated_at`` (when the memory's present wording was written), else
``created_at``. Both are when Mem0 wrote its record, so the date is labelled
"import". ``expiration_date`` is the last day a memory counts, and
``replaced_by`` names the memory that took its place: both end the claim.
"""

import hashlib
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Iterable, Iterator, List, Optional

from revien.importers.base import (
    ImportUnit, error_unit, load_json, parse_iso_timestamp, select_owner, warn)

_KEPT_FIELDS = (
    "user_id", "agent_id", "app_id", "run_id", "session_id", "actor_id", "role",
    "attributed_to", "categories", "synthesized", "created_at", "updated_at",
    "expiration_date", "replaced_by", "metadata",
)


def _records(path: str) -> List[Any]:
    """The memories in the file, whichever of the saved shapes it has."""
    data = load_json(path)
    pages = data if isinstance(data, list) else [data]
    if not (pages and all(isinstance(p, dict) and isinstance(p.get("results"), list)
                          for p in pages)):
        if not isinstance(data, list):
            raise ValueError(
                f"{path}: not a saved Mem0 get_all() response: no \"results\" "
                "list. (Mem0's \"memory export\" fills a schema of your own and "
                "holds no memories to import; save get_all() instead.)")
        records = data
    else:
        records = [r for p in pages for r in p["results"]]
        count = pages[0].get("count")
        if isinstance(count, int) and count > len(records):
            warn(f"{path}: Mem0 counted {count} memories and this file holds "
                 f"{len(records)}. Save every page to bring the rest.")
        relations = sum(len(p.get("relations") or []) for p in pages)
        if relations:
            warn(f"{path}: {relations} graph relation(s) were left out: Mem0 "
                 "gives them no id and no date.")
    if records and not any(isinstance(r, dict) and isinstance(r.get("memory"), str)
                           for r in records):
        raise ValueError(
            f"{path}: no entry has a \"memory\" text, so this is not a saved "
            "Mem0 get_all() response.")
    return records


def _day_after(value: Any) -> Optional[datetime]:
    """Mem0 hides a memory once its expiration day (UTC) is over."""
    day = parse_iso_timestamp(value)
    if day is None:
        return None
    return datetime(day.year, day.month, day.day, tzinfo=timezone.utc) + timedelta(days=1)


def iter_units(path: str, owners: Iterable[str] = ()) -> Iterator[ImportUnit]:
    """One ImportUnit per memory. ``owners``: the Mem0 user_ids to bring in;
    needed only when the file holds more than one (see base.select_owner)."""
    records = select_owner(
        _records(path),
        lambda r: str(r["user_id"]) if r.get("user_id") else None,
        owners, path, "user", "--user")
    by_id = {str(r["id"]): r for r in records if isinstance(r, dict) and r.get("id")}

    for index, record in enumerate(records):
        marker = f"mem0:memory:error:{index}"
        try:
            text = record["memory"]
            if not isinstance(text, str):
                raise TypeError("\"memory\" is not text")
            memory_id = record.get("id") or hashlib.sha1(
                f"{record.get('user_id')}\n{text}".encode("utf-8")).hexdigest()[:16]
            source_id = f"mem0:memory:{memory_id}"
            replaced_by = record.get("replaced_by")
            replacement = by_id.get(str(replaced_by)) or {}
            ends = [t for t in (_day_after(record.get("expiration_date")),
                                parse_iso_timestamp(replacement.get("created_at")))
                    if t is not None]
            session = record.get("run_id") or record.get("session_id")
            metadata: Dict = {
                k: record[k] for k in _KEPT_FIELDS if record.get(k) not in (None, [], {})}
            yield ImportUnit(
                source_id=source_id,
                ingest_key=source_id,
                content=text.strip(),
                content_type="note",
                timestamp=(parse_iso_timestamp(record.get("updated_at"))
                           or parse_iso_timestamp(record.get("created_at"))),
                timestamp_source="import",
                origin_runtime="mem0",
                session_key=str(session) if session else None,
                metadata=metadata,
                is_claim=True,
                valid_until=min(ends) if ends else None,
                no_longer_true=bool(replaced_by),
            )
        except Exception as exc:  # noqa: BLE001 - one bad memory must not kill the batch
            yield error_unit(marker, "mem0", "note", exc)
