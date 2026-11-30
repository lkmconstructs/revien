"""
A fact archived for disuse and later said again comes back.

Before: dedup's exact and fuzzy layers matched invalidated nodes like live
ones, so a fresh mention merged into the archived node, bumped its access
count, and left it invalidated. Recall skips invalidated nodes, so the fact
stayed gone however often it was repeated.

Now dedup splits invalidated nodes by why they were retired:

* retired by housekeeping (the retention sweep's ``retention_archive``, the
  consolidation orphan pass): the fresh mention is the evidence the sweep
  lacked, so the SAME node is revived, keeping its id, edges and history;
* retired by a person or a newer fact (superseded, corrected, deleted from a
  distilled note, declined, invalidated over the API, no reason given): it
  stays retired and never absorbs the mention, which becomes a new node.

A live node with the same label always wins over an archived one.
"""

import os
import tempfile
from datetime import datetime, timedelta, timezone

import pytest

from revien.graph.operations import GraphOperations
from revien.graph.schema import Node, NodeType, SourceType
from revien.graph.store import GraphStore
from revien.ingestion.dedup import Deduplicator
from revien.ingestion.pipeline import IngestionInput, IngestionPipeline

from tests.test_semantic_dedup import _DedupVectorIndex, _PhraseEmbedder


@pytest.fixture
def store():
    fd, path = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    s = GraphStore(db_path=path)
    yield s
    s.close()
    try:
        os.unlink(path)
    except PermissionError:  # pragma: no cover - Windows WAL handle race
        pass


def _mk(label, node_type=NodeType.FACT):
    return Node(
        node_type=node_type, label=label, content=label,
        source_type=SourceType.EXTRACTED, confidence=1.0,
    )


def _archive(ops, node_id, reason="retention_archive",
             actor="scheduler:retention"):
    ops.invalidate_node(node_id, reason=reason, construct_id=actor)


def _backdate(store, node_id, days):
    old = datetime.now(timezone.utc) - timedelta(days=days)
    store.update_node(node_id, last_referenced=old, _audit_op=None)


class TestRevive:
    def test_exact_mention_revives_archived_node(self, store):
        ops = GraphOperations(store)
        dedup = Deduplicator(store, ops)
        old = store.add_node(_mk("Team standup moved to Tuesdays"))
        _backdate(store, old.node_id, 400)
        _archive(ops, old.node_id)

        got, is_new = dedup.deduplicate_node(_mk("Team standup moved to Tuesdays"))

        assert is_new is False
        assert got.node_id == old.node_id
        revived = store.get_node(old.node_id)
        assert revived.invalidated_at is None
        # Freshness clock reset, or the next sweep archives it straight back.
        assert revived.last_referenced > datetime.now(timezone.utc) - timedelta(minutes=1)
        md = revived.metadata
        assert "_invalidated_reason" not in md
        assert md["_revived_from_reason"] == "retention_archive"
        assert "_revived_at" in md
        ops_log = [row["op"] for row in store.get_node_audit(old.node_id)]
        assert ops_log.index("invalidate") < ops_log.index("revive")

    def test_fuzzy_mention_revives_archived_node(self, store):
        ops = GraphOperations(store)
        dedup = Deduplicator(store, ops)
        old = store.add_node(_mk("PostgreSQL"))
        _archive(ops, old.node_id)

        got, is_new = dedup.deduplicate_node(_mk("Postgres", NodeType.FACT))

        assert is_new is False
        assert got.node_id == old.node_id
        assert store.get_node(old.node_id).invalidated_at is None

    def test_orphan_invalidation_is_revivable(self, store):
        ops = GraphOperations(store)
        dedup = Deduplicator(store, ops)
        old = store.add_node(_mk("Prefers dark roast"))
        _archive(ops, old.node_id, reason="orphan: no edges at consolidation",
                 actor="dream_consolidation")

        got, is_new = dedup.deduplicate_node(_mk("Prefers dark roast"))

        assert (got.node_id, is_new) == (old.node_id, False)
        assert store.get_node(old.node_id).invalidated_at is None

    def test_revived_node_survives_next_sweep(self, store):
        ops = GraphOperations(store)
        dedup = Deduplicator(store, ops)
        old = store.add_node(_mk("Team standup moved to Tuesdays"))
        _backdate(store, old.node_id, 400)
        _archive(ops, old.node_id)
        dedup.deduplicate_node(_mk("Team standup moved to Tuesdays"))

        result = ops.apply_retention(mode="archive", days=180)

        assert result["archived"] == 0
        assert store.get_node(old.node_id).invalidated_at is None

    def test_live_node_wins_over_archived_twin(self, store):
        ops = GraphOperations(store)
        dedup = Deduplicator(store, ops)
        archived = store.add_node(_mk("Team standup moved to Tuesdays"))
        _archive(ops, archived.node_id)
        live = store.add_node(_mk("Team standup moved to Tuesdays"))

        got, is_new = dedup.deduplicate_node(_mk("Team standup moved to Tuesdays"))

        assert (got.node_id, is_new) == (live.node_id, False)
        assert store.get_node(archived.node_id).invalidated_at is not None


class TestStaysRetired:
    @pytest.mark.parametrize("reason", [
        "superseded_by:node-123",
        "late_history:node-123",
        "corrected in distilled note (superseded_by node-123)",
        "user deleted from distilled note",
        "declined 3x",
        "wrong, said the user",
        "",
    ])
    def test_retired_by_person_or_newer_fact_makes_new_node(self, store, reason):
        ops = GraphOperations(store)
        dedup = Deduplicator(store, ops)
        old = store.add_node(_mk("Team standup moved to Tuesdays"))
        _archive(ops, old.node_id, reason=reason, actor="someone")

        got, is_new = dedup.deduplicate_node(_mk("Team standup moved to Tuesdays"))

        assert is_new is True
        assert got.node_id != old.node_id
        still = store.get_node(old.node_id)
        assert still.invalidated_at is not None
        assert still.access_count == 0  # never touched by the merge
        assert "revive" not in [r["op"] for r in store.get_node_audit(old.node_id)]

    def test_fuzzy_layer_skips_retired_node(self, store):
        ops = GraphOperations(store)
        dedup = Deduplicator(store, ops)
        old = store.add_node(_mk("PostgreSQL"))
        _archive(ops, old.node_id, reason="superseded_by:node-9")

        got, is_new = dedup.deduplicate_node(_mk("Postgres"))

        assert is_new is True
        assert got.node_id != old.node_id


class TestSemanticLayer:
    _VECTORS = {
        "reader dislikes when pacing slows": [1.0, 0.0, 0.0, 0.0],
        "reader felt the pacing died mid-book": [0.985, 0.17, 0.0, 0.0],
    }

    def _dedup(self, store, monkeypatch):
        monkeypatch.setenv("REVIEN_SEMANTIC_DEDUP", "1")
        sem = _DedupVectorIndex(store, _PhraseEmbedder(self._VECTORS))
        return Deduplicator(store, GraphOperations(store), semantic=sem), sem

    def test_paraphrase_revives_archived_node(self, store, monkeypatch):
        dedup, sem = self._dedup(store, monkeypatch)
        old = store.add_node(_mk("reader dislikes when pacing slows",
                                 NodeType.PREFERENCE))
        sem.index_node(old.node_id, old.label, old.content)
        _archive(dedup.ops, old.node_id)

        got, is_new = dedup.deduplicate_node(
            _mk("reader felt the pacing died mid-book", NodeType.PREFERENCE))

        assert (got.node_id, is_new) == (old.node_id, False)
        assert store.get_node(old.node_id).invalidated_at is None

    def test_paraphrase_never_revives_superseded_node(self, store, monkeypatch):
        dedup, sem = self._dedup(store, monkeypatch)
        old = store.add_node(_mk("reader dislikes when pacing slows",
                                 NodeType.PREFERENCE))
        sem.index_node(old.node_id, old.label, old.content)
        _archive(dedup.ops, old.node_id, reason="superseded_by:node-9")

        got, is_new = dedup.deduplicate_node(
            _mk("reader felt the pacing died mid-book", NodeType.PREFERENCE))

        assert is_new is True
        assert store.get_node(old.node_id).invalidated_at is not None


class TestThroughIngest:
    def test_archived_fact_said_again_is_live(self, store):
        pipe = IngestionPipeline(store)
        text = "We decided to use PostgreSQL for the database layer."
        pipe.ingest(IngestionInput(source_id="s1", content=text))
        ops = GraphOperations(store)
        extracted = [n for n in store.list_nodes(limit=1000)
                     if n.node_type != NodeType.CONTEXT]
        assert extracted, "extractor found nothing to archive"
        for n in extracted:
            _archive(ops, n.node_id)

        out = pipe.ingest(IngestionInput(source_id="s2", content=text))

        for n in extracted:
            assert store.get_node(n.node_id).invalidated_at is None, n.label
        assert out.nodes_deduplicated >= len(extracted)


class TestRereadVersusNewMention:
    """A unit that already vouched for a node is re-reading it (the session
    adapters re-read a whole growing file on every sync); a unit that has
    not is a new mention. Only a new mention may revive a node or keep it
    fresh, and a re-read never turns a retired node into a new live one."""

    def test_reread_of_retired_node_merges_without_copy(self, store):
        ops = GraphOperations(store)
        dedup = Deduplicator(store, ops)
        first, _ = dedup.deduplicate_node(_mk("Team standup moved to Tuesdays"),
                                          unit_id="session:a")
        _archive(ops, first.node_id, reason="superseded_by:node-9")

        got, is_new = dedup.deduplicate_node(
            _mk("Team standup moved to Tuesdays"), unit_id="session:a")

        assert (got.node_id, is_new) == (first.node_id, False)
        assert store.get_node(first.node_id).invalidated_at is not None

    def test_new_unit_on_retired_node_makes_new_node(self, store):
        ops = GraphOperations(store)
        dedup = Deduplicator(store, ops)
        first, _ = dedup.deduplicate_node(_mk("Team standup moved to Tuesdays"),
                                          unit_id="session:a")
        _archive(ops, first.node_id, reason="superseded_by:node-9")

        got, is_new = dedup.deduplicate_node(
            _mk("Team standup moved to Tuesdays"), unit_id="session:b")

        assert is_new is True
        assert store.get_node(first.node_id).invalidated_at is not None

    def test_reread_never_revives(self, store):
        ops = GraphOperations(store)
        dedup = Deduplicator(store, ops)
        first, _ = dedup.deduplicate_node(_mk("Team standup moved to Tuesdays"),
                                          unit_id="session:a")
        _archive(ops, first.node_id)

        got, is_new = dedup.deduplicate_node(
            _mk("Team standup moved to Tuesdays"), unit_id="session:a")

        assert (got.node_id, is_new) == (first.node_id, False)
        assert store.get_node(first.node_id).invalidated_at is not None

    def test_new_unit_revives(self, store):
        ops = GraphOperations(store)
        dedup = Deduplicator(store, ops)
        first, _ = dedup.deduplicate_node(_mk("Team standup moved to Tuesdays"),
                                          unit_id="session:a")
        _archive(ops, first.node_id)

        got, is_new = dedup.deduplicate_node(
            _mk("Team standup moved to Tuesdays"), unit_id="session:b")

        assert (got.node_id, is_new) == (first.node_id, False)
        assert store.get_node(first.node_id).invalidated_at is None

    def test_new_mention_keeps_live_node_fresh(self, store):
        ops = GraphOperations(store)
        dedup = Deduplicator(store, ops)
        node, _ = dedup.deduplicate_node(_mk("Team standup moved to Tuesdays"),
                                         unit_id="session:a")
        _backdate(store, node.node_id, 400)

        dedup.deduplicate_node(_mk("Team standup moved to Tuesdays"),
                               unit_id="session:b")

        assert ops.apply_retention(mode="archive", days=180)["archived"] == 0
        assert store.get_node(node.node_id).invalidated_at is None

    def test_reread_does_not_keep_live_node_fresh(self, store):
        ops = GraphOperations(store)
        dedup = Deduplicator(store, ops)
        node, _ = dedup.deduplicate_node(_mk("Team standup moved to Tuesdays"),
                                         unit_id="session:a")
        _backdate(store, node.node_id, 400)
        stale_clock = store.get_node(node.node_id).last_referenced

        dedup.deduplicate_node(_mk("Team standup moved to Tuesdays"),
                               unit_id="session:a")

        assert store.get_node(node.node_id).last_referenced == stale_clock
        assert ops.apply_retention(mode="archive", days=180)["archived"] == 1

    def test_reread_prefers_its_own_node_over_live_twin(self, store):
        ops = GraphOperations(store)
        dedup = Deduplicator(store, ops)
        mine, _ = dedup.deduplicate_node(_mk("Team standup moved to Tuesdays"),
                                         unit_id="session:a")
        _archive(ops, mine.node_id, reason="superseded_by:node-9")
        twin = store.add_node(_mk("Team standup moved to Tuesdays"))

        got, _ = dedup.deduplicate_node(_mk("Team standup moved to Tuesdays"),
                                        unit_id="session:a")

        assert got.node_id == mine.node_id
        assert store.get_node(twin.node_id).access_count == 0


class TestGrowingSession:
    """End to end through the pipeline, with a keyed growing session: the
    shape the Claude Code and Codex adapters ingest on every sync."""

    TEXT = "We decided to use PostgreSQL for the database layer."

    def _extracted(self, store):
        return [n for n in store.list_nodes(limit=10000)
                if n.node_type != NodeType.CONTEXT]

    def _sync(self, pipe, key, content):
        return pipe.ingest(IngestionInput(
            source_id=key, content=content, ingest_key=key))

    @pytest.mark.parametrize("reason", ["superseded_by:node-9",
                                        "retention_archive"])
    def test_sync_of_same_session_leaves_retired_facts_alone(self, store, reason):
        pipe = IngestionPipeline(store)
        ops = GraphOperations(store)
        self._sync(pipe, "sess-1", self.TEXT)
        facts = self._extracted(store)
        assert facts, "extractor found nothing"
        for n in facts:
            _archive(ops, n.node_id, reason=reason)

        self._sync(pipe, "sess-1", self.TEXT + "\nThe weather was nice today.")

        labels = {n.label for n in facts}
        live_copies = [n for n in self._extracted(store)
                       if n.label in labels and n.invalidated_at is None]
        assert live_copies == []
        for n in facts:
            assert store.get_node(n.node_id).invalidated_at is not None, n.label

    def test_other_session_revives_archived_facts(self, store):
        pipe = IngestionPipeline(store)
        ops = GraphOperations(store)
        self._sync(pipe, "sess-1", self.TEXT)
        facts = self._extracted(store)
        for n in facts:
            _archive(ops, n.node_id)

        self._sync(pipe, "sess-2", self.TEXT)

        for n in facts:
            assert store.get_node(n.node_id).invalidated_at is None, n.label
