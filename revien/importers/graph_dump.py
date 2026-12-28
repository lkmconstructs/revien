"""
Revien graph-dump parsing, shared by the Zep and Graphiti importers.

Zep is built on Graphiti, and their records have the same three kinds:
episodes (the words that were put in), nodes (entities) and edges (facts
between two entities, each with the period it held for). Neither tool writes
an export file. Both can list every record, so the file read here is those
listings saved as they came, under the names the tools use for them:

    {"episodes": [...], "nodes": [...], "edges": [...]}

docs/IMPORTING.md has the script that writes it for each. A part may be
missing, and may be a saved result page ({"items": [...], "next_cursor"}).

What becomes what:

    episode  one unit, its words verbatim, dated by its reference time. When
             a fact in the file was taken from it, the words are all it is
             (``text_only``): the fact carries its own period, and a second
             copy extracted from the words would outlive it.
    edge     one unit, the fact's sentence, linked to both entities, with
             valid_at/invalid_at as the claim's window. ``expired_at`` is
             when the tool RETIRED the fact, not when it stopped being true:
             it ends the claim and leaves the end of the window open.
    node     the name, as the entity a fact links to. Its ``summary`` and
             attributes are not imported (a running digest of the facts, with
             no date of its own); how many had one is reported.

Embeddings are dropped: Revien makes its own.
"""

import hashlib
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, Iterable, Iterator, List, Optional, Set, Tuple

from revien.importers.base import (
    ImportUnit, error_unit, load_json, parse_iso_timestamp, render_turns,
    select_owner, warn)

_PARTS = ("episodes", "nodes", "edges")
# Digests the tools write about their own records. Reported, never imported.
_DERIVED = ("observations", "thread_summaries", "document_summaries",
            "communities", "sagas")
_SPOKEN = {"user", "assistant"}
_MACHINE_ROLES = {"system", "tool", "function"}


@dataclass(frozen=True)
class Dialect:
    """What differs between the two tools."""
    runtime: str                    # origin_runtime and the source_id prefix
    owner_fields: Tuple[str, ...]   # whose record it is, first one present
    owner_noun: str
    owner_flag: str
    said_fields: Tuple[str, ...]    # an episode's reference time


def _part(data: Dict, name: str, path: str) -> List[Any]:
    value = data.get(name)
    if isinstance(value, dict) and isinstance(value.get("items"), list):
        if value.get("next_cursor"):
            warn(f"{path}: \"{name}\" is one page of a longer list. "
                 "Save every page to bring the rest.")
        value = value["items"]
    if value is None:
        return []
    if not isinstance(value, list):
        raise ValueError(f"{path}: \"{name}\" is not a list.")
    return value


def _uuid(record: Dict) -> Optional[str]:
    # "uuid_" is the attribute name in Zep's Python SDK, and what a dump of
    # its objects made without their aliases carries.
    value = record.get("uuid") or record.get("uuid_")
    return str(value) if value else None


def _id_or_digest(record: Dict, *basis: Any) -> str:
    return _uuid(record) or hashlib.sha1(
        "\n".join(str(b) for b in basis).encode("utf-8")).hexdigest()[:16]


def _said_at(record: Dict, fields: Iterable[str]) -> Tuple[Optional[datetime], str]:
    """(time, label): when the words were said if the record tells, else when
    the tool wrote its record."""
    for name in fields:
        at = parse_iso_timestamp(record.get(name))
        if at is not None:
            return at, "content"
    return parse_iso_timestamp(record.get("created_at")), "import"


def iter_units(path: str, dialect: Dialect,
               owners: Iterable[str] = ()) -> Iterator[ImportUnit]:
    """One ImportUnit per episode, then one per fact."""
    data = load_json(path)
    if not isinstance(data, dict) or not any(name in data for name in _PARTS):
        raise ValueError(
            f"{path}: expected a JSON object with \"episodes\", \"nodes\" and "
            "\"edges\" lists. docs/IMPORTING.md has the script that writes one.")

    def owner_of(record: Dict) -> Optional[str]:
        for name in dialect.owner_fields:
            if record.get(name) is not None:
                return str(record[name])
        return None

    kind_of: Dict[int, str] = {}
    records: List[Any] = []
    for name in _PARTS:
        for record in _part(data, name, path):
            if not isinstance(record, dict):
                record = {"_not_an_object": type(record).__name__}
            kind_of[id(record)] = name
            records.append(record)
    records = select_owner(
        records, owner_of, owners, path, dialect.owner_noun, dialect.owner_flag)
    episodes, nodes, edges = (
        [r for r in records if kind_of[id(r)] == name] for name in _PARTS)

    digests = sum(1 for n in nodes if n.get("summary"))
    if digests:
        warn(f"{path}: {digests} entity summaries were left out "
             "(the facts they sum up are imported).")
    for name in _DERIVED:
        if data.get(name):
            warn(f"{path}: \"{name}\" were left out: the tool wrote them from "
                 "the facts and episodes that are imported.")

    partial = sum(1 for e in edges if e.get("episode_uuids_truncated"))
    if partial:
        warn(f"{path}: {partial} facts name only some of the episodes they came "
             "from. Revien also takes facts from the episodes left unnamed.")

    yield from _episode_units(episodes, _episodes_with_facts(episodes, edges), dialect)
    yield from _fact_units(edges, nodes, episodes, dialect)


def _origins(edge: Dict) -> List[str]:
    """The ids of the episodes a fact was taken from."""
    found = edge.get("episode_uuids") or edge.get("episodes") or []
    return [str(u) for u in found] if isinstance(found, list) else []


def _episodes_with_facts(episodes: List[Dict], edges: List[Dict]) -> Set[str]:
    """Ids of the episodes that a fact in this file was taken from. Graphiti
    records the link on both sides."""
    facts = [e for e in edges if isinstance(e.get("fact"), str) and e["fact"].strip()]
    ids = {_uuid(e) for e in facts} - {None}
    cited = {u for e in facts for u in _origins(e)}
    for ep in episodes:
        links = ep.get("entity_edges")
        if isinstance(links, list) and _uuid(ep) and ids & {str(u) for u in links}:
            cited.add(_uuid(ep))
    return cited


def _episode_units(episodes: List[Dict], with_facts: Set[str],
                   dialect: Dialect) -> Iterator[ImportUnit]:
    runtime = dialect.runtime
    for index, ep in enumerate(episodes):
        try:
            if "_not_an_object" in ep:
                raise TypeError(f"expected an object, got {ep['_not_an_object']}")
            text = ep.get("content")
            if not isinstance(text, str):
                raise TypeError("\"content\" is not text")
            text = text.strip()
            # Zep v2/v3 call the kind of speaker role_type and the name role;
            # v4 calls them role and role_name.
            role = ep.get("role_type") or ep.get("role")
            if role in _MACHINE_ROLES:
                text = ""  # a tool's output is not something anyone said
            elif text and role in _SPOKEN:
                text = render_turns([(role, text)])
            kind = ep.get("source")
            source_id = f"{runtime}:episode:{_id_or_digest(ep, text, ep.get('created_at'))}"
            at, at_source = _said_at(ep, dialect.said_fields)
            thread = ep.get("thread_uuid") or ep.get("thread_id") or ep.get("session_id")
            yield ImportUnit(
                source_id=source_id,
                ingest_key=source_id,
                content=text,
                content_type=("conversation" if role or kind == "message"
                              else "document"),
                timestamp=at,
                timestamp_source=at_source,
                origin_runtime=runtime,
                session_key=str(thread) if thread else None,
                text_only=_uuid(ep) in with_facts,
                metadata=_present({
                    "title": ep.get("name"), "kind": kind,
                    "source_description": ep.get("source_description"),
                    "role": ep.get("role"), "role_name": ep.get("role_name"),
                    "document_id": ep.get("document_id"),
                    "group_id": ep.get("group_id"),
                    "created_at": ep.get("created_at"),
                    "metadata": ep.get("metadata") or ep.get("episode_metadata"),
                }),
            )
        except Exception as exc:  # noqa: BLE001 - one bad record must not kill the batch
            yield error_unit(f"{runtime}:episode:error:{index}", runtime,
                             "conversation", exc)


def _fact_units(edges: List[Dict], nodes: List[Dict], episodes: List[Dict],
                dialect: Dialect) -> Iterator[ImportUnit]:
    runtime = dialect.runtime
    names = {_uuid(n): n["name"].strip() for n in nodes
             if isinstance(n.get("name"), str) and n["name"].strip()}
    said = {_uuid(e): at for e in episodes
            for at, label in [_said_at(e, dialect.said_fields)]
            if at is not None and label == "content"}

    # Every member edge of a Zep hyperedge carries the same fact: one fact,
    # linked to every entity it names.
    groups: Dict[str, List[Dict]] = {}
    for index, edge in enumerate(edges):
        key = edge.get("hyperedge_uuid") or _uuid(edge) or f"#{index}"
        groups.setdefault(str(key), []).append(edge)

    for index, (key, members) in enumerate(groups.items()):
        edge = members[0]
        try:
            if "_not_an_object" in edge:
                raise TypeError(f"expected an object, got {edge['_not_an_object']}")
            fact = edge.get("fact")
            if fact is not None and not isinstance(fact, str):
                raise TypeError("\"fact\" is not text")
            fact = (fact or "").strip()  # an "episodic" edge has none
            links: List[str] = []
            for member in members:
                for end in ("source", "target"):
                    name = (names.get(str(member.get(f"{end}_node_uuid")))
                            or member.get(f"{end}_node_name"))
                    if isinstance(name, str) and name.strip() and name.strip() not in links:
                        links.append(name.strip())
            origins = _origins(edge)
            at, at_source = _said_at(edge, ("reference_time",))
            if at_source == "import":
                # When it was said is when its first episode was said.
                heard = [said[u] for u in origins if u in said]
                if heard:
                    at, at_source = min(heard), "content"
            if key.startswith("#"):
                key = _id_or_digest(edge, fact, *links)
            source_id = f"{runtime}:fact:{key}"
            yield ImportUnit(
                source_id=source_id,
                ingest_key=source_id,
                content=fact,
                content_type="note",
                timestamp=at,
                timestamp_source=at_source,
                origin_runtime=runtime,
                links=links,
                metadata=_present({
                    "relation": edge.get("name"), "entities": links,
                    "episodes": origins, "group_id": edge.get("group_id"),
                    "attributes": edge.get("attributes"),
                    "valid_at": edge.get("valid_at"),
                    "invalid_at": edge.get("invalid_at"),
                    "expired_at": edge.get("expired_at"),
                    "created_at": edge.get("created_at"),
                }),
                is_claim=True,
                valid_from=parse_iso_timestamp(edge.get("valid_at")),
                valid_until=parse_iso_timestamp(edge.get("invalid_at")),
                no_longer_true=bool(edge.get("expired_at")),
            )
        except Exception as exc:  # noqa: BLE001 - one bad record must not kill the batch
            yield error_unit(f"{runtime}:fact:error:{index}", runtime, "note", exc)


def _present(fields: Dict) -> Dict:
    return {k: v for k, v in fields.items() if v not in (None, "", [], {})}
