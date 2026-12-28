"""Storage for who said what: the ``said`` table.

One row per claim, stored conversation and speaker: this speaker said this
claim, and the sentence is at these characters of that conversation's stored
text. No row means the speaker is unknown. A mixin on GraphStore, like
forget_store.py; what a capture knows about its speakers comes from
revien/ingestion/spoken.py.

The table holds ids, a role and two numbers. It never holds a word of what
was said: a quote is read from the conversation when it is shown, so
``forget`` has no copy of it to find here.
"""

import os
import sqlite3
from typing import Dict, Iterable, List, Optional, Tuple

from .forget_store import _locked


class SpokenStoreMixin:
    # The ONLY place this table's DDL lives. New tables only, nothing to
    # backfill (a memory stored before this has no speaker, and none is
    # guessed), so there is no user_version step: it is created when missing.
    _SAID_DDL = """
        CREATE TABLE IF NOT EXISTS said (
            claim_id TEXT NOT NULL REFERENCES nodes(node_id) ON DELETE CASCADE,
            context_id TEXT NOT NULL REFERENCES nodes(node_id) ON DELETE CASCADE,
            speaker TEXT NOT NULL CHECK (speaker IN ('user', 'assistant')),
            from_char INTEGER,
            to_char INTEGER,
            PRIMARY KEY (claim_id, context_id, speaker)
        );
        CREATE INDEX IF NOT EXISTS idx_said_context ON said(context_id);

        -- The text a position points into has changed, by whatever route.
        -- The position is dropped here, in the same statement, so a writer
        -- that knows nothing of this table can never leave a quote pointing
        -- at other words. A writer that has both texts puts it back
        -- (moved_quotes / place_quotes).
        CREATE TRIGGER IF NOT EXISTS said_text_changed
        AFTER UPDATE OF content ON nodes
        WHEN OLD.content IS NOT NEW.content
        BEGIN
            UPDATE said SET from_char = NULL, to_char = NULL
            WHERE context_id = NEW.node_id;
        END;
    """
    _SAID_OBJECTS = ("said", "idx_said_context", "said_text_changed")

    def _ensure_said_table(self, conn: sqlite3.Connection) -> None:
        have = conn.execute(
            "SELECT COUNT(*) FROM sqlite_master WHERE name IN (?,?,?)",
            self._SAID_OBJECTS).fetchone()[0]
        if have < len(self._SAID_OBJECTS):
            conn.executescript(self._SAID_DDL)
            self._commit(conn)

    @_locked
    def record_said(self, claim_id: str, context_id: str,
                    stretches: Iterable[Tuple[int, int, str]]) -> None:
        """This claim was said in this conversation: (from, to, speaker) for
        each speaker who said it. A repeat moves the position."""
        conn = self._get_conn()
        conn.executemany(
            "INSERT INTO said (claim_id, context_id, speaker, from_char, to_char) "
            "VALUES (?,?,?,?,?) ON CONFLICT(claim_id, context_id, speaker) "
            "DO UPDATE SET from_char = excluded.from_char, to_char = excluded.to_char",
            [(claim_id, context_id, s, a, b) for a, b, s in stretches])
        self._commit(conn)

    @_locked
    def said_bulk(self, claim_ids: Iterable[str]) -> Dict[str, List[Dict]]:
        """{claim id: [{context_id, speaker, from_char, to_char}]}. A claim
        with no rows has an unknown speaker."""
        ids = list(claim_ids)
        out: Dict[str, List[Dict]] = {i: [] for i in ids}
        conn = self._get_conn()
        for start in range(0, len(ids), 500):
            chunk = ids[start:start + 500]
            for c, ctx, who, a, b in conn.execute(
                    "SELECT claim_id, context_id, speaker, from_char, to_char "
                    "FROM said WHERE claim_id IN (%s) "
                    "ORDER BY claim_id, context_id, speaker"
                    % ",".join("?" * len(chunk)), chunk):
                out[c].append({"context_id": ctx, "speaker": who,
                               "from_char": a, "to_char": b})
        return out

    # ── keeping a position on its words when the text changes ─────

    @staticmethod
    def moved_quotes(conn: sqlite3.Connection, node_id: str, old: str,
                     new: str) -> List[tuple]:
        """Where each quote from ``node_id`` is once its text ``old`` has
        become ``new``. Read it BEFORE the UPDATE, and give it to
        place_quotes after.

        A quote follows its sentence only when the sentence is there as many
        times as before, so its turn in the text still names the same one.
        Otherwise it stays dropped."""
        if (old or "") == (new or ""):
            return []
        kept = len(os.path.commonprefix([old or "", new or ""]))
        out = []
        for rowid, a, b in conn.execute(
                "SELECT rowid, from_char, to_char FROM said "
                "WHERE context_id = ? AND from_char IS NOT NULL", (node_id,)):
            if b > kept:
                words = old[a:b]
                if not words or old.count(words) != new.count(words):
                    continue
                at = -1
                for _ in range(old.count(words, 0, a) + 1):
                    at = new.find(words, at + len(words) if at >= 0 else 0)
                if at < 0:
                    continue
                a, b = at, at + len(words)
            out.append((a, b, rowid))
        return out

    @staticmethod
    def place_quotes(conn: sqlite3.Connection, moved: List[tuple]) -> None:
        conn.executemany(
            "UPDATE said SET from_char = ?, to_char = ? WHERE rowid = ?", moved)
