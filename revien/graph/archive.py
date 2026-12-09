"""Archive a conversation with what only it vouched for, and undo it.

``POST /v1/nodes/{id}/archive`` hides a context node (the stored text of a
conversation or a turn) and every node that no other live unit vouches for.
``POST /v1/nodes/{id}/revive`` brings back exactly what such an archive took.

Archive is not forget and not delete (docs/FORGET_SPEC.md §1): content is
retained, no forget record is written, nothing is scrubbed, and every archive
can be undone.

Who vouched for what is read from ``node_provenance`` alone, the record every
writer makes when it creates a node or merges into one (FORGET_SPEC §3).
Edges and text are never used to decide. An edge from the conversation is
read only to LIST a node nobody can prove was written by it.

The rule, for a node the conversation's unit vouched for:

* it is archived with the conversation when every other unit that vouched
  for it is itself archived ("live" means the unit has a stored record, a
  context node, that is not archived);
* it is kept, and listed with the reason, when it is pinned or curated, its
  ownership is unproven, it is a name or a topic (``entity`` / ``topic``), or
  another live unit vouches for it. A unit with no stored record to look at
  counts as live: Revien does not archive on a guess.

The undo revives what the archive took (each node it took carries
``_archived_with: <context node id>``), and only that. It also brings back a
node this unit vouches for that another conversation's archive took: once
this unit is live again, the rule above no longer holds for that node. A node
archived for any other reason (the retention sweep, a supersession, a
person's own correction) stays archived and is listed.
"""

from typing import Dict, Iterable, List, Optional, Set

from revien.graph.schema import Node, NodeType
from revien.graph.units import describe, is_unproven, UNPROVEN_PREFIX

#: ``_invalidated_reason`` of every node a conversation archive takes.
ARCHIVE_REASON = "conversation_archive"
ARCHIVE_ACTOR = "api:archive"
REVIVE_ACTOR = "api:revive"

#: Node types a conversation archive leaves alone: names and topics are
#: shared vocabulary, not something one conversation said. (An open decision
#: for the owner; see the proposal of 2026-12-07.)
KEPT_TYPES = (NodeType.ENTITY, NodeType.TOPIC)


def _is_holder(node: Node) -> bool:
    from revien.forget.engine import is_holder
    return is_holder(node)


def _is_tombstone(node_id: str) -> bool:
    from revien.forget.engine import is_tombstone
    return is_tombstone(node_id)


def _guard(node: Node, rows: List[Dict]) -> Optional[str]:
    """Why a node the unit vouched for is kept whoever else vouched for it:
    pinned, curated, or ownership unproven. None: no such reason."""
    if node.pinned:
        return "pinned"
    if (node.metadata or {}).get("curated"):
        return "curated"
    if any(is_unproven(r["unit_id"]) for r in rows):
        return "unproven"
    return None


def _brief(node: Node) -> Dict:
    return {"node_id": node.node_id, "node_type": node.node_type.value,
            "label": node.label}


def _sorted(items: Iterable[Dict]) -> List[Dict]:
    return sorted(items, key=lambda d: d["node_id"])


class ConversationArchive:
    def __init__(self, store, ops):
        self.store = store
        self.ops = ops

    # ── reading the record ────────────────────────────────

    def _units_of(self, node_id: str) -> List[str]:
        """The units that wrote this context node (proven rows only)."""
        return sorted({r["unit_id"] for r in self.store.get_provenance(node_id)
                       if not is_unproven(r["unit_id"])})

    def _members(self, units: Iterable[str]) -> List[str]:
        ids: Set[str] = set()
        for u in units:
            ids.update(m["node_id"] for m in self.store.nodes_of_unit(u))
        return sorted(ids)

    def _unit_live(self, unit_id: str, archiving: Set[str],
                   cache: Dict[str, Optional[bool]]) -> Optional[bool]:
        """True: the unit has a live stored record. False: every stored
        record it has is archived (or is being archived now). None: it has
        no stored record to look at (counted as live by the caller)."""
        if unit_id in cache:
            return cache[unit_id]
        ids = [m["node_id"] for m in self.store.nodes_of_unit(unit_id)]
        nodes = self.store.get_nodes_bulk(ids) if ids else {}
        holders = [n for n in nodes.values()
                   if n is not None and not _is_tombstone(n.node_id)
                   and _is_holder(n)]
        if not holders:
            out = None
        else:
            out = any(n.invalidated_at is None and n.node_id not in archiving
                      for n in holders)
        cache[unit_id] = out
        return out

    def _marked(self, key: str, value: str, live: bool) -> List[Node]:
        """Nodes whose metadata ``key`` is ``value``, archived or live."""
        conn = self.store._get_conn()
        cond = "IS NULL" if live else "IS NOT NULL"
        with self.store._lock:
            rows = conn.execute(
                f"SELECT node_id FROM nodes WHERE invalidated_at {cond} AND "
                f"json_extract(metadata, '$.{key}') = ?", (value,)).fetchall()
        got = self.store.get_nodes_bulk([r[0] for r in rows]) if rows else {}
        return [n for n in got.values() if n is not None]

    # ── archive ───────────────────────────────────────────

    def _plan(self, target: Node, units: List[str]) -> Dict:
        """Read only. What an archive of ``target`` takes and keeps."""
        tid = target.node_id
        members = self._members(units)
        nodes = self.store.get_nodes_bulk(members) if members else {}
        prov = self.store.get_provenance_bulk(members) if members else {}
        unit_set = set(units)

        # The unit's own stored records go first: they decide liveness. One
        # the guards keep (a pinned imported message, say) is left to the
        # loop below, which lists it as kept.
        take: Dict[str, Node] = {tid: target}
        for nid, n in nodes.items():
            if n is not None and not _is_tombstone(nid) and _is_holder(n) \
                    and nid != tid and n.invalidated_at is None \
                    and _guard(n, prov.get(nid, [])) is None:
                take[nid] = n
        archiving = set(take)

        kept: Dict[str, Dict] = {}
        already: Dict[str, Dict] = {}
        cache: Dict[str, Optional[bool]] = {}

        for nid in members:
            n = nodes.get(nid)
            if n is None or _is_tombstone(nid) or nid in take:
                continue
            if n.invalidated_at is not None:
                if (n.metadata or {}).get("_archived_with") != tid:
                    already[nid] = {
                        **_brief(n),
                        "reason": (n.metadata or {}).get(
                            "_invalidated_reason", "") or "no reason recorded"}
                continue
            rows = prov.get(nid, [])
            by = []
            reason = _guard(n, rows)
            if reason:
                pass
            elif n.node_type in KEPT_TYPES:
                reason = "name_or_topic"
            else:
                others = sorted({r["unit_id"] for r in rows} - unit_set)
                for u in others:
                    if self._unit_live(u, archiving, cache) is not False:
                        by.append(u)
                if by:
                    reason = "vouched_elsewhere"
            if reason:
                entry = {**_brief(n), "reason": reason}
                if by:
                    entry["by"] = by
                    unknown = [u for u in by if cache.get(u) is None]
                    if unknown:
                        entry["no_stored_record"] = unknown
                kept[nid] = entry
            else:
                take[nid] = n

        # Listed, never decided: what an `unproven:` marker names for this
        # unit, and what an edge joins to the conversation with no proven
        # owner at all.
        listed: Set[str] = set()
        for u in units:
            listed.update(m["node_id"]
                          for m in self.store.nodes_of_unit(UNPROVEN_PREFIX + u))
        for e in self.store.get_edges_for_node(tid):
            listed.add(e.target_node_id if e.source_node_id == tid
                       else e.source_node_id)
        listed -= set(take) | set(kept) | set(already) | set(members)
        if listed:
            extra = self.store.get_nodes_bulk(sorted(listed))
            extra_prov = self.store.get_provenance_bulk(sorted(listed))
            for nid in sorted(listed):
                n = extra.get(nid)
                if n is None or _is_tombstone(nid) or n.invalidated_at is not None:
                    continue
                rows = extra_prov.get(nid, [])
                if not rows:
                    kept[nid] = {**_brief(n), "reason": "hand_added"}
                elif all(is_unproven(r["unit_id"]) for r in rows):
                    kept[nid] = {**_brief(n), "reason": "unproven"}
                # a node another unit provably wrote is that unit's business

        return {"take": take, "kept": kept, "already": already}

    def _answer(self, target: Node, units: List[str], plan: Dict) -> Dict:
        tid = target.node_id
        archived = {n.node_id: _brief(n)
                    for n in self._marked("_archived_with", tid, live=False)}
        kept = _sorted(plan["kept"].values())
        already = _sorted(plan["already"].values())
        out = {
            "status": "archived",
            "verb": "archive",
            "node_id": tid,
            "units": [{"unit_id": u, "description": describe(u)} for u in units],
            "archived": _sorted(archived.values()),
            "kept": kept,
            "already_archived": already,
            "counts": {"archived": len(archived), "kept": len(kept),
                       "already_archived": len(already)},
            "message": (
                "Archived: hidden from recall, content kept, nothing "
                "forgotten or deleted. POST /v1/nodes/"
                f"{tid}/revive brings back exactly what this archive took."),
        }
        if not units:
            out["status"] = "archived_node_only"
            out["message"] = (
                "Archived this node only: no unit is recorded as having "
                "written it (it was saved before ownership was recorded), so "
                "nothing it may have vouched for was decided. Nothing was "
                "forgotten or deleted.")
        return out

    def archive(self, node_id: str, actor: str = ARCHIVE_ACTOR) -> Dict:
        store = self.store
        with store._capture_lock, store.transaction(immediate=True):
            target = store.get_node(node_id)
            if target is None or _is_tombstone(node_id):
                return {"status": "not_found", "node_id": node_id}
            if not _is_holder(target):
                return {
                    "status": "refused", "reason": "not_a_conversation",
                    "node_id": node_id,
                    "message": (
                        "Archive with dependents takes a context node (the "
                        "stored text of a conversation or turn). To archive "
                        "this one node, use POST /v1/nodes/{id}/invalidate. "
                        "Nothing was changed.")}
            units = self._units_of(node_id)
            if not units:
                plan = {"take": {node_id: target}, "kept": {}, "already": {}}
            else:
                plan = self._plan(target, units)
            for nid, n in plan["take"].items():
                if n.invalidated_at is None:
                    self.ops.invalidate_node(
                        nid, reason=ARCHIVE_REASON, construct_id=actor,
                        archived_with=node_id, audit_op="archive")
                elif nid == node_id and \
                        (n.metadata or {}).get("_archived_with") != node_id:
                    # The conversation was archived on its own before (the
                    # single-node invalidate): keep its original time and
                    # reason, and mark it so the undo finds it.
                    store.update_node(
                        nid, metadata={**(n.metadata or {}),
                                       "_archived_with": node_id},
                        _audit_op="archive", _audit_actor=actor)
            target = store.get_node(node_id)
            return self._answer(target, units, plan)

    # ── undo ──────────────────────────────────────────────

    def revive(self, node_id: str, actor: str = REVIVE_ACTOR) -> Dict:
        store = self.store
        with store._capture_lock, store.transaction(immediate=True):
            target = store.get_node(node_id)
            if target is None or _is_tombstone(node_id):
                return {"status": "not_found", "node_id": node_id}
            units = self._units_of(node_id) if _is_holder(target) else []

            bring: Dict[str, Node] = {}
            if target.invalidated_at is not None:
                bring[node_id] = target
            for n in self._marked("_archived_with", node_id, live=False):
                bring[n.node_id] = n
            left: Dict[str, Dict] = {}
            if units:
                members = self._members(units)
                nodes = store.get_nodes_bulk(members) if members else {}
                for nid, n in nodes.items():
                    if n is None or _is_tombstone(nid) or nid in bring \
                            or n.invalidated_at is None:
                        continue
                    md = n.metadata or {}
                    if md.get("_invalidated_reason") == ARCHIVE_REASON:
                        # Another conversation's archive took it while this
                        # one was archived; this unit vouches for it again.
                        bring[nid] = n
                    else:
                        left[nid] = {**_brief(n), "reason": md.get(
                            "_invalidated_reason", "") or "no reason recorded"}
            for nid in sorted(bring):
                self.ops.revive_node(
                    nid, reason=f"archive of {node_id} undone",
                    construct_id=actor, revived_with=node_id)

            revived = {n.node_id: _brief(n)
                       for n in self._marked("_revived_with", node_id, live=True)}
            left_list = _sorted(left.values())
            return {
                "status": "revived",
                "verb": "revive",
                "node_id": node_id,
                "units": [{"unit_id": u, "description": describe(u)}
                          for u in units],
                "revived": _sorted(revived.values()),
                "left_archived": left_list,
                "counts": {"revived": len(revived),
                           "left_archived": len(left_list)},
                "message": (
                    "Revived: live again with the same id, edges and "
                    "history; the archive stays in the audit trail. Nodes "
                    "archived for another reason stay archived "
                    "(left_archived)."),
            }
