"""
Revien Importers — shared plumbing: export unwrapping, the ImportUnit
envelope, and the loop that hands units to the ingestion pipeline.

Every per-source importer (chatgpt.py, claude.py, readwise.py, mem0.py,
zep.py, letta.py, graphiti.py) parses its export into a stream of ImportUnit objects and lets run_import() do the
actual ingesting — one IngestionInput per unit, one pipeline.ingest() call
each. That keeps the deny-list check, context fence, and idempotent
ingest_key refresh (revien/ingestion/pipeline.py) in the single place that
already owns them; an importer never writes to the store directly.
"""

import json
import re
import sys
import zipfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

from revien.ingestion.pipeline import (
    IngestionInput, IngestionPipeline, _ingest_deny_set, claim_has_ended)
from revien.ingestion.spoken import ASSISTANT, USER, compose

# Case-insensitive match for the member we're looking for inside a zip,
# at any depth (ChatGPT/Claude exports sometimes nest it one folder in).
_CONVERSATIONS_JSON = "conversations.json"


def open_export(path: str) -> bytes:
    """Read an export file's raw bytes, unwrapping a zip if given one.

    Accepts either a .zip archive (the file OpenAI/Claude.ai actually hand
    you when you export) or a direct .json/.csv path (already unzipped, or
    a Readwise CSV, which is never zipped). A zip is searched for every
    member literally named "conversations.json" (case-insensitive), at any
    depth — never extracted to disk, read straight out of the archive. If
    more than one matches (F10: e.g. a re-zipped export nesting a prior
    export inside it), the SHALLOWEST path wins and the others are named in
    a one-line stderr warning rather than silently picked/ignored.

    Raises FileNotFoundError if path doesn't exist, and ValueError if a
    zip is given but contains no conversations.json member.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Export not found: {path}")

    if zipfile.is_zipfile(p):
        with zipfile.ZipFile(p) as zf:
            matches = [
                name for name in zf.namelist()
                if Path(name).name.lower() == _CONVERSATIONS_JSON
            ]
            if not matches:
                raise ValueError(
                    f"{path}: zip has no conversations.json member (looked at any depth)."
                )
            matches.sort(key=lambda n: len(Path(n).parts))
            chosen, others = matches[0], matches[1:]
            if others:
                sys.stderr.write(
                    f"WARNING: {path}: multiple conversations.json members found; "
                    f"using the shallowest {chosen!r}, ignoring {others!r}.\n"
                )
            return zf.read(chosen)

    return p.read_bytes()


def load_json(path: str) -> Any:
    """Parse a plain JSON file (a Mem0, Zep, Letta or Graphiti export).

    These tools never hand out a zip, so one is refused by name instead of
    being searched for a conversations.json it cannot hold. Raises
    FileNotFoundError, or ValueError when the file is not JSON."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Export not found: {path}")
    if zipfile.is_zipfile(p):
        raise ValueError(f"{path}: expected a JSON file, got a zip. Unzip it first.")
    try:
        return json.loads(p.read_bytes().decode("utf-8-sig"))
    except ValueError as exc:  # JSONDecodeError and UnicodeDecodeError
        raise ValueError(f"{path}: not a JSON file ({exc})") from exc


def warn(message: str) -> None:
    """One line on stderr about something an import left out or could not see
    (the same channel open_export uses)."""
    sys.stderr.write(f"WARNING: {message}\n")


def select_owner(
    records: List[Any],
    owner_of: Callable[[Dict], Optional[str]],
    wanted: Iterable[str],
    path: str,
    noun: str,
    flag: str,
) -> List[Any]:
    """Keep one person's records. Revien holds ONE person's memory, and the
    tools these exports come from hold many: importing two people's memories
    into one graph would make each speak for the other.

    With no ``wanted``: a file of one owner (or of none) passes whole, and a
    file of several is refused with a ValueError naming them. With
    ``wanted``: only those owners' records pass, and a name that is not in
    the file is a ValueError. A record with no owner never counts as a
    second one; it is left out, and counted in a warning, only when
    ``wanted`` is given. Records that are not objects pass through, for the
    importer to report."""
    wanted = [str(w) for w in wanted]
    owners = {id(r): owner_of(r) for r in records if isinstance(r, dict)}
    present = sorted({o for o in owners.values() if o is not None})

    def listed(names: List[str]) -> str:
        return (", ".join(ascii(n) for n in names[:10])
                + (f" and {len(names) - 10} more" if len(names) > 10 else ""))

    if not wanted:
        if len(present) > 1:
            raise ValueError(
                f"{path}: this file holds {len(present)} {noun}s ({listed(present)}). "
                "Revien keeps one person's memory, so nothing was imported. "
                f"Name yours with {flag} (repeat it for more than one).")
        return records
    missing = [w for w in wanted if w not in present]
    if missing:
        raise ValueError(
            f"{path}: no {noun} {listed(missing)} in this file "
            f"(it holds: {listed(present) or 'none'}).")
    kept = [r for r in records
            if not isinstance(r, dict) or owners[id(r)] in wanted]
    unowned = sum(1 for o in owners.values() if o is None)
    if unowned:
        warn(f"{path}: {unowned} record(s) name no {noun} and were left out.")
    return kept


def error_unit(marker: str, runtime: str, content_type: str,
               problem: object) -> "ImportUnit":
    """The error-marker unit for one item that failed to parse (see
    ImportUnit.error): the batch goes on, run_import logs it."""
    text = (f"{type(problem).__name__}: {problem}"
            if isinstance(problem, Exception) else str(problem))
    return ImportUnit(
        source_id=marker, ingest_key=marker, content="",
        content_type=content_type, timestamp=None, origin_runtime=runtime,
        error=text)


def slugify(text: str) -> str:
    """S2: delegates to the shared leaf-module `slug` in revien.graph.text
    (one implementation, not two copies) — 'untitled' fallback for
    empty/all-punctuation input (obsidian's own default is 'section'; nothing
    here is ever a section). Name kept for the importers that already import
    it (readwise.py).

    Deliberately imports from revien.graph.text, NOT revien.adapters.obsidian
    or revien.adapters: importing revien.adapters' __init__ loads
    generic_api/ollama_adapter, which pull in an HTTP client library —
    importers must never load one (S no-network guarantee; see
    test_no_network_imports)."""
    from revien.graph.text import slug as _slug
    return _slug(text, empty="untitled")


# Seconds with a fraction of any length. Python 3.10's fromisoformat takes
# exactly 3 or 6 digits; a Go service or Neo4j writes anywhere from 1 to 9.
_FRACTION_RE = re.compile(r"(:\d{2})\.(\d+)")


def parse_iso_timestamp(value) -> Optional[datetime]:
    """ISO 8601, optionally with a trailing 'Z' (swapped for '+00:00' since
    datetime.fromisoformat only accepts a bare 'Z' from Python 3.11, and this
    project targets >=3.10). A naive result is assumed UTC — every export
    this package reads stamps UTC on the wire. None on missing/unparseable
    input, never guessed. Shared by claude.py and readwise.py (S4) —
    readwise.py layers its own older-format strptime fallback on top."""
    if not value:
        return None
    text = str(value).strip()
    if not text:
        return None
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    text = _FRACTION_RE.sub(
        lambda m: f"{m.group(1)}.{m.group(2)[:6].ljust(6, '0')}", text, count=1)
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


def render_turns(messages: List[Tuple[str, str]]) -> str:
    """Render (role, text) pairs — role is "user" or "assistant" — as the
    same transcript shape the rule extractor already knows how to read:
    hermes_provider.py's "User: ...\\nAssistant: ..." per turn
    (hermes_provider.py:624). A new turn starts at every "user" message
    that follows prior content; consecutive same-role messages (a user
    edit followed by another user message with no assistant reply
    between them, or multi-part assistant output) stay in the current
    turn. Turns are joined by a blank line. The text carries who said
    each message (revien/ingestion/spoken.py)."""
    pieces: List[tuple] = []
    for role, text in messages:
        turn = "\n" if role == "user" and pieces else ""
        pieces.append((turn + ("User: " if role == "user" else "Assistant: "),
                       text, USER if role == "user" else ASSISTANT))
    return compose(pieces)


@dataclass
class ImportUnit:
    """One importable thing — a whole ChatGPT/Claude conversation, one
    Readwise highlight, one memory or fact from another memory tool — parsed and ready to become an IngestionInput.
    Mirrors IngestionInput's own field names so run_import() can pass
    almost everything straight through.

    `error` (F3): set by an importer's iter_units when ONE item (e.g. one
    malformed conversation in an otherwise-good export) fails to parse. A
    generator that raises is dead after the exception — it can't just skip
    ahead to the next conversation — so a per-item parse failure is instead
    turned into an error-marker unit (content/timestamp left at their
    defaults) that run_import logs and skips, rather than killing the whole
    batch. A normal unit always has error=None.

    `timestamp_source`: "content" when the timestamp is when the words were
    said, "import" when it is only when the source tool wrote its record.

    `is_claim`: the content is one memory or fact the source already
    distilled, so it is stored whole as one claim. `valid_from` /
    `valid_until` / `no_longer_true`: what the source says about when it
    held. `text_only`: the source supplies this text's claims as units of
    their own, so none are extracted from it. See IngestionInput for all."""
    source_id: str
    ingest_key: str
    content: str
    content_type: str
    timestamp: Optional[datetime]
    origin_runtime: str
    origin_source: str = "import"
    session_key: Optional[str] = None
    links: List[str] = field(default_factory=list)
    metadata: Dict = field(default_factory=dict)
    error: Optional[str] = None
    timestamp_source: str = "content"
    is_claim: bool = False
    valid_from: Optional[datetime] = None
    valid_until: Optional[datetime] = None
    no_longer_true: bool = False
    text_only: bool = False


@dataclass
class ImportReport:
    """Summary counts for one run_import() call. `errors` keeps only the
    first 20 (source_id, message) pairs — enough to diagnose a bad export
    without an unbounded list for a bulk import gone wrong. `units_ended`
    counts the units (within ingested or unchanged) whose claim the source
    says is over: stored as history, out of default recall."""
    units_seen: int = 0
    units_ingested: int = 0
    units_unchanged: int = 0
    units_denied: int = 0
    units_suppressed: int = 0
    units_skipped_empty: int = 0
    units_ended: int = 0
    nodes_created: int = 0
    edges_created: int = 0
    errors: List[Tuple[str, str]] = field(default_factory=list)


_MAX_IMPORT_ERRORS = 20


def run_import(
    units: Iterable[ImportUnit],
    pipeline: Optional[IngestionPipeline],
    dry_run: bool = False,
    progress: Optional[Callable[[ImportUnit], None]] = None,
    override_suppression: bool = False,
) -> ImportReport:
    """Feed every unit through the pipeline, one IngestionInput per unit.

    dry_run=True parses and counts everything (including which units the
    deny list would catch) but never calls pipeline.ingest() — nothing is
    written (pipeline may be None). units_ingested/units_unchanged are only
    meaningful for a real run; a dry run reports units that WOULD be
    ingested as units_ingested with nodes_created/edges_created left at 0
    (unknown without writing).

    One unit's failure — whether an importer-caught per-item parse error
    (ImportUnit.error) or a pipeline.ingest() exception — is caught, logged
    into report.errors, and counted; it never aborts the rest of the batch.
    The `units` ITERATOR itself is also guarded (F3): if the generator
    raises directly instead of yielding an error-marker unit, that's logged
    too and iteration stops there (the generator is dead after raising —
    nothing more can be pulled from it), rather than propagating and losing
    every count collected so far.
    """
    report = ImportReport()
    denied = _ingest_deny_set()
    it = iter(units)

    while True:
        try:
            unit = next(it)
        except StopIteration:
            break
        except Exception as exc:  # noqa: BLE001 - the iterator itself failed
            if len(report.errors) < _MAX_IMPORT_ERRORS:
                report.errors.append(("<import>", str(exc)))
            break

        report.units_seen += 1

        if unit.error:
            if len(report.errors) < _MAX_IMPORT_ERRORS:
                report.errors.append((unit.source_id, unit.error))
        elif not unit.content or not unit.content.strip():
            report.units_skipped_empty += 1
        elif unit.source_id in denied:
            report.units_denied += 1
        elif dry_run:
            report.units_ingested += 1
            report.units_ended += claim_has_ended(unit)
        else:
            try:
                output = pipeline.ingest(IngestionInput(
                    source_id=unit.source_id,
                    content=unit.content,
                    content_type=unit.content_type,
                    timestamp=unit.timestamp,
                    timestamp_source=unit.timestamp_source,
                    metadata=unit.metadata,
                    links=unit.links,
                    ingest_key=unit.ingest_key,
                    origin_runtime=unit.origin_runtime,
                    origin_source=unit.origin_source,
                    session_key=unit.session_key,
                    override_suppression=override_suppression,
                    is_claim=unit.is_claim,
                    valid_from=unit.valid_from,
                    valid_until=unit.valid_until,
                    no_longer_true=unit.no_longer_true,
                    text_only=unit.text_only,
                ))
            except Exception as exc:  # noqa: BLE001 - one bad unit must not sink the batch
                if len(report.errors) < _MAX_IMPORT_ERRORS:
                    report.errors.append((unit.source_id, str(exc)))
            else:
                if output.suppressed:
                    # A forget said this unit must not come back
                    # (docs/FORGET_SPEC.md §6): counted, never written.
                    report.units_suppressed += 1
                    if progress is not None:
                        progress(unit)
                    continue
                # F2: unchanged vs ingested. A keyed re-ingest of
                # byte-identical content is pipeline.ingest()'s true no-op
                # path: 0 new nodes, 0 new edges, refreshed=False, the
                # EXISTING context node's id comes back. The FIRST-ever
                # ingest of a unit ALSO has refreshed=False (it isn't a
                # refresh either) but creates real nodes, so refreshed alone
                # can't distinguish "nothing happened" from "first ingest" —
                # both node/edge counts AND refreshed are needed. A keyed
                # REFRESH (content changed) counts as ingested even when
                # re-extraction happened to add 0 new nodes/edges — the
                # plan's "nodes created or refreshed" — because refreshed is
                # True there. A denied unit never reaches here (caught
                # above); the only other empty-id return is "content was
                # entirely recall re-entry" (fence), which a real export's
                # own words never trigger.
                if (
                    output.context_node_id
                    and not output.refreshed
                    and output.nodes_created == 0
                    and output.edges_created == 0
                ):
                    report.units_unchanged += 1
                else:
                    report.units_ingested += 1
                    report.nodes_created += output.nodes_created
                    report.edges_created += output.edges_created
                report.units_ended += claim_has_ended(unit)

        if progress is not None:
            progress(unit)

    return report
