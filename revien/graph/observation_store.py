"""Storage for observations: which claims belong together, and nothing else.

An observation has no wording, no count and no verdict in the database. All of
that is worked out from the claims and the conversations when it is read
(revien/observations.py), so an archive, a forget or a correction needs no
second bookkeeping, and there is no copy of anyone's words to scrub.
"""

import sqlite3
from typing import Dict, FrozenSet, Iterable, List, Optional, Set, Tuple

from .forget_store import _locked, _now


class ObservationStoreMixin:
    _OBSERVATION_DDL = """
        CREATE TABLE IF NOT EXISTS observations (
            observation_id TEXT PRIMARY KEY,
            formed_at TEXT NOT NULL,
            dismissed_at TEXT
        );
        CREATE TABLE IF NOT EXISTS observation_claims (
            observation_id TEXT NOT NULL
                REFERENCES observations(observation_id) ON DELETE CASCADE,
            claim_id TEXT NOT NULL REFERENCES nodes(node_id) ON DELETE CASCADE,
            PRIMARY KEY (observation_id, claim_id)
        );
        CREATE INDEX IF NOT EXISTS idx_observation_claims_claim
            ON observation_claims(claim_id);
    """
    _OBSERVATION_OBJECTS = (
        "observations", "observation_claims", "idx_observation_claims_claim")

    def _ensure_observation_tables(self, conn: sqlite3.Connection) -> None:
        have = conn.execute(
            "SELECT COUNT(*) FROM sqlite_master WHERE name IN (?,?,?)",
            self._OBSERVATION_OBJECTS).fetchone()[0]
        if have < len(self._OBSERVATION_OBJECTS):
            conn.executescript(self._OBSERVATION_DDL)
            self._commit(conn)

    @_locked
    def list_observations(self) -> List[Dict]:
        """Every stored group: {observation_id, formed_at, dismissed_at,
        claim_ids}, oldest first."""
        conn = self._get_conn()
        members: Dict[str, List[str]] = {}
        for oid, cid in conn.execute(
                "SELECT observation_id, claim_id FROM observation_claims "
                "ORDER BY observation_id, claim_id"):
            members.setdefault(oid, []).append(cid)
        return [{"observation_id": o, "formed_at": f, "dismissed_at": d,
                 "claim_ids": members.get(o, [])}
                for o, f, d in conn.execute(
                    "SELECT observation_id, formed_at, dismissed_at "
                    "FROM observations ORDER BY formed_at, observation_id")]

    @_locked
    def observations_of(self, claim_ids: Iterable[str]) -> Dict[str, List[str]]:
        """{observation id: all its claim ids} for the live groups that hold
        any of these claims."""
        ids = list(claim_ids)
        conn = self._get_conn()
        found = set()
        for start in range(0, len(ids), 500):
            chunk = ids[start:start + 500]
            found.update(r[0] for r in conn.execute(
                "SELECT DISTINCT c.observation_id FROM observation_claims c "
                "JOIN observations o ON o.observation_id = c.observation_id "
                "WHERE o.dismissed_at IS NULL AND c.claim_id IN (%s)"
                % ",".join("?" * len(chunk)), chunk))
        return {oid: [r[0] for r in conn.execute(
            "SELECT claim_id FROM observation_claims WHERE observation_id = ? "
            "ORDER BY claim_id", (oid,))] for oid in sorted(found)}

    @_locked
    def set_observation(self, observation_id: str,
                        claim_ids: Iterable[str]) -> None:
        """Make this group hold exactly these claims."""
        ids = sorted(claim_ids)
        with self.transaction(immediate=True) as conn:
            conn.execute(
                "INSERT OR IGNORE INTO observations (observation_id, formed_at) "
                "VALUES (?,?)", (observation_id, _now()))
            conn.execute("DELETE FROM observation_claims WHERE observation_id = ?",
                         (observation_id,))
            # A claim forgotten since it was read is gone: leave it out.
            conn.executemany(
                "INSERT INTO observation_claims SELECT ?, node_id FROM nodes "
                "WHERE node_id = ?", [(observation_id, c) for c in ids])

    @_locked
    def delete_observation(self, observation_id: str) -> None:
        conn = self._get_conn()
        conn.execute("DELETE FROM observations WHERE observation_id = ?",
                     (observation_id,))
        self._commit(conn)

    @_locked
    def dismiss_observation(self, observation_id: str,
                            dismissed: bool = True) -> bool:
        """A person says these do not belong together (or takes it back)."""
        conn = self._get_conn()
        done = conn.execute(
            "UPDATE observations SET dismissed_at = ? WHERE observation_id = ?",
            (_now() if dismissed else None, observation_id)).rowcount > 0
        self._commit(conn)
        return done

    # ── reads for facts-only recall (revien/facts.py) ─────

    @_locked
    def live_claim_texts(self) -> List[Tuple[str, str]]:
        """(id, content) of every live node that states something."""
        return self._get_conn().execute(
            "SELECT node_id, content FROM nodes WHERE invalidated_at IS NULL "
            "AND node_type NOT IN ('context','entity','topic','skill')").fetchall()

    @_locked
    def each_context_text(self, look, sources: Optional[List[str]] = None) -> None:
        """Call ``look(id, text)`` for every live stored conversation, one at
        a time, in the order they were stored."""
        where, args = "", []
        if sources is not None:
            where = f" AND origin_runtime IN ({','.join('?' * len(sources))})"
            args = list(sources)
        for row in self._get_conn().execute(
                "SELECT node_id, content FROM nodes WHERE node_type = 'context' "
                f"AND invalidated_at IS NULL{where} ORDER BY rowid", args):
            look(row[0], row[1] or "")

    @_locked
    def contexts_of(self, claim_ids: Iterable[str]) -> Dict[str, List]:
        """{claim id: the stored conversations an edge joins it to}."""
        ids = list(claim_ids)
        conn = self._get_conn()
        pairs = set()
        for start in range(0, len(ids), 400):
            chunk = ids[start:start + 400]
            marks = ",".join("?" * len(chunk))
            for mine, other in (("source_node_id", "target_node_id"),
                                ("target_node_id", "source_node_id")):
                pairs.update(conn.execute(
                    f"SELECT e.{mine}, n.node_id FROM edges e "
                    f"JOIN nodes n ON n.node_id = e.{other} "
                    f"WHERE e.{mine} IN ({marks}) AND n.node_type = 'context' "
                    "AND n.invalidated_at IS NULL", chunk))
        nodes = self.get_nodes_bulk({c for _, c in pairs})
        out: Dict[str, List] = {}
        for claim, ctx in sorted(pairs):
            if nodes.get(ctx) is not None:
                out.setdefault(claim, []).append(nodes[ctx])
        return out

    @_locked
    def open_candidate_pairs(self, claim_ids: Iterable[str]) -> Set[FrozenSet[str]]:
        """Pairs of these claims queued for a person to say which one holds."""
        ids = set(claim_ids)
        return {frozenset(r) for r in self._get_conn().execute(
            "SELECT existing_node_id, new_node_id FROM supersession_candidates "
            "WHERE resolved_at IS NULL") if set(r) <= ids}

    @_locked
    def claims_of_contexts_with(self, words: Iterable[str],
                                claim_ids: Iterable[str]) -> Set[str]:
        """Which of these claims an edge joins to a live stored conversation
        that has any of these words in it."""
        words, ids, found = list(words), list(claim_ids), set()
        conn = self._get_conn()
        has = " OR ".join(["instr(lower(n.content), ?) > 0"] * len(words))
        for start in range(0, len(ids), 400):
            chunk = ids[start:start + 400]
            marks = ",".join("?" * len(chunk))
            for mine, other in (("source_node_id", "target_node_id"),
                                ("target_node_id", "source_node_id")):
                found.update(r[0] for r in conn.execute(
                    f"SELECT DISTINCT e.{mine} FROM edges e "
                    f"JOIN nodes n ON n.node_id = e.{other} "
                    f"WHERE e.{mine} IN ({marks}) AND n.node_type = 'context' "
                    f"AND n.invalidated_at IS NULL AND ({has})",
                    [*chunk, *words]))
        return found

    @_locked
    def disputed_with(self, claim_ids: Iterable[str]) -> Set[str]:
        """The claims that a live conflict edge, or a pair waiting for a
        person's decision, sets against any of these."""
        ids, found = list(claim_ids), set()
        conn = self._get_conn()
        for start in range(0, len(ids), 400):
            chunk = ids[start:start + 400]
            marks = ",".join("?" * len(chunk))
            for a, b in (("source", "target"), ("target", "source")):
                found.update(r[0] for r in conn.execute(
                    f"SELECT {b}_node_id FROM edges WHERE {a}_node_id IN ({marks}) "
                    "AND edge_type IN ('conflicts_with','contradicts') "
                    "AND invalidated_at IS NULL", chunk))
            for a, b in (("existing", "new"), ("new", "existing")):
                found.update(r[0] for r in conn.execute(
                    f"SELECT {b}_node_id FROM supersession_candidates "
                    f"WHERE {a}_node_id IN ({marks}) AND resolved_at IS NULL", chunk))
        return found - set(ids)
