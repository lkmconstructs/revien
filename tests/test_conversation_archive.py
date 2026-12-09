"""Archive a conversation with what only it vouched for, and undo it.

One test per rule of the proposal "Revien: archive a conversation with what
it vouched for" (2026-12-07), plus the guards on the API caller's item key.
Each fails when the code that guards its rule is removed.
"""

import os
import tempfile

import pytest
from fastapi.testclient import TestClient

from revien.daemon.server import create_app
from revien.graph.archive import ARCHIVE_REASON, ConversationArchive
from revien.graph.operations import GraphOperations
from revien.graph.schema import Edge, EdgeType, Node, NodeType, SourceType
from revien.graph.store import GraphStore
from revien.ingestion.pipeline import IngestionInput, IngestionPipeline

FACT_A = "User: I prefer dark roast coffee. We decided to ship the beta on Friday."
FACT_SHARED = "User: I prefer dark roast coffee."


@pytest.fixture
def db(tmp_path):
    return str(tmp_path / "archive.db")


@pytest.fixture
def client(db):
    with TestClient(create_app(db_path=db)) as c:
        yield c


def ingest(client, content, key=None, source_id=None):
    body = {"source_id": source_id or f"sanctum-mobile:t:{key or 'nokey'}",
            "content": content}
    if key is not None:
        body["ingest_key"] = key
    r = client.post("/v1/ingest", json=body)
    assert r.status_code == 200, r.text
    return r.json()


def recalled(client, query):
    r = client.post("/v1/recall", json={
        "query": query, "top_n": 20, "include_context": True})
    assert r.status_code == 200, r.text
    return {x["node_id"] for x in r.json()["results"]}


def by_label(db, label, node_type=None):
    s = GraphStore(db_path=db)
    try:
        return [n for n in s.list_nodes(limit=10000)
                if n.label == label
                and (node_type is None or n.node_type == node_type)]
    finally:
        s.close()


def node(db, node_id):
    s = GraphStore(db_path=db)
    try:
        return s.get_node(node_id)
    finally:
        s.close()


def live_ids(db):
    s = GraphStore(db_path=db)
    try:
        return {n.node_id for n in s.list_nodes(limit=10000)
                if n.invalidated_at is None}
    finally:
        s.close()


# ── Change 1: an API caller names its item ─────────────────────────────

class TestItemKey:
    def test_keyed_ingest_records_ownership_under_the_item(self, client, db):
        a = ingest(client, FACT_A, key="turn-1")
        assert a["unit_id"] == "item:rest:turn-1"
        s = GraphStore(db_path=db)
        try:
            owned = {m["node_id"] for m in s.nodes_of_unit("item:rest:turn-1")}
        finally:
            s.close()
        decision = by_label(db, "ship the beta on Friday")[0]
        assert {a["context_node_id"], decision.node_id} <= owned

    def test_unkeyed_capture_behaves_as_before(self, client, db):
        a = ingest(client, FACT_A)
        assert a["unit_id"] is None
        s = GraphStore(db_path=db)
        try:
            prov = s.get_provenance(a["context_node_id"])
            # a shared channel: a one-off capture id, no stable unit
            assert [p["unit_id"][:8] for p in prov] == ["capture:"]
            assert not any(p["unit_id"].startswith("item:") for p in prov)
        finally:
            s.close()
        r = client.post(f"/v1/nodes/{a['context_node_id']}/invalidate")
        assert r.status_code == 200 and r.json()["status"] == "invalidated"
        # single-node invalidate is unchanged: the decision stays live
        decision = by_label(db, "ship the beta on Friday")[0]
        assert node(db, decision.node_id).invalidated_at is None

    @pytest.mark.parametrize("bad", ["", "   ", "a\nb", "x" * 513])
    def test_bad_key_is_refused(self, client, bad):
        r = client.post("/v1/ingest", json={
            "source_id": "s", "content": FACT_A, "ingest_key": bad})
        assert r.status_code == 400

    def test_key_cannot_refresh_another_sources_record(self, client, db):
        """An API key lives in its own namespace: naming an importer's key
        does not find (and overwrite) that import's stored conversation."""
        s = GraphStore(db_path=db)
        try:
            p = IngestionPipeline(s)
            imported = p.ingest(IngestionInput(
                source_id="openai:conversation:abc", content=FACT_SHARED,
                ingest_key="openai:conversation:abc"))
        finally:
            s.close()
        a = ingest(client, "User: overwritten text.",
                   key="openai:conversation:abc",
                   source_id="openai:conversation:abc")
        assert a["context_node_id"] != imported.context_node_id
        assert node(db, imported.context_node_id).content == FACT_SHARED

    def test_key_never_adopts_an_unkeyed_record(self, client, db):
        """The adoption fallback (pre-R3 sessions) is off for API keys: a
        caller-chosen source_id must not hand it another source's node."""
        old = ingest(client, FACT_SHARED, source_id="claude-code:proj:stem")
        a = ingest(client, "User: something else.", key="k",
                   source_id="claude-code:proj:stem")
        assert a["context_node_id"] != old["context_node_id"]
        assert node(db, old["context_node_id"]).content == FACT_SHARED

    @pytest.mark.parametrize("extra", [
        {"origin_runtime": "claude-code", "session_key": "sess-1"},
        {"source_id": "claude-code:proj:sess-1"},
    ])
    def test_key_wins_over_a_declared_or_derived_session(self, client, db, extra):
        """A keyed API capture is recorded under its item, never under an
        adapter session it declares or its source_id derives."""
        body = {"source_id": "sanctum-mobile:t:1", "content": FACT_A,
                "ingest_key": "turn-1", **extra}
        a = client.post("/v1/ingest", json=body).json()
        assert a["unit_id"] == "item:rest:turn-1"
        s = GraphStore(db_path=db)
        try:
            units = {p["unit_id"] for p in s.get_provenance(a["context_node_id"])}
        finally:
            s.close()
        assert units == {"item:rest:turn-1"}

    def test_same_key_same_bytes_is_a_no_op(self, client):
        a = ingest(client, FACT_A, key="turn-1")
        b = ingest(client, FACT_A, key="turn-1")
        assert b["context_node_id"] == a["context_node_id"]
        assert b["nodes_created"] == 0


# ── Change 2: archive a conversation with what only it vouched for ──────

class TestArchive:
    def test_fact_learned_from_one_turn_goes_with_it(self, client, db):
        a = ingest(client, FACT_A, key="turn-1")
        decision = by_label(db, "ship the beta on Friday")[0]
        assert decision.node_id in recalled(client, "ship the beta Friday")

        r = client.post(f"/v1/nodes/{a['context_node_id']}/archive")
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["units"][0]["unit_id"] == "item:rest:turn-1"
        archived = {x["node_id"] for x in body["archived"]}
        assert {a["context_node_id"], decision.node_id} <= archived

        got = recalled(client, "ship the beta Friday")
        assert decision.node_id not in got
        assert a["context_node_id"] not in got
        n = node(db, decision.node_id)
        assert n.metadata["_invalidated_reason"] == ARCHIVE_REASON
        assert n.metadata["_archived_with"] == a["context_node_id"]

    def test_shared_fact_survives_until_both_turns_are_archived(self, client, db):
        a = ingest(client, FACT_A, key="turn-1")
        b = ingest(client, FACT_SHARED, key="turn-2")
        pref = by_label(db, "dark roast coffee")
        assert len(pref) == 1
        pid = pref[0].node_id

        r = client.post(f"/v1/nodes/{a['context_node_id']}/archive").json()
        kept = {x["node_id"]: x for x in r["kept"]}
        assert kept[pid]["reason"] == "vouched_elsewhere"
        assert kept[pid]["by"] == ["item:rest:turn-2"]
        assert pid in recalled(client, "dark roast coffee")

        r = client.post(f"/v1/nodes/{b['context_node_id']}/archive").json()
        assert pid in {x["node_id"] for x in r["archived"]}
        assert pid not in recalled(client, "dark roast coffee")

    def test_fact_another_source_vouches_for_is_kept(self, client, db):
        s = GraphStore(db_path=db)
        try:
            IngestionPipeline(s).ingest(IngestionInput(
                source_id="claude-code:proj:sess-1", content=FACT_SHARED,
                origin_runtime="claude-code", session_key="sess-1"))
        finally:
            s.close()
        a = ingest(client, FACT_SHARED, key="turn-1")
        pid = by_label(db, "dark roast coffee")[0].node_id
        r = client.post(f"/v1/nodes/{a['context_node_id']}/archive").json()
        kept = {x["node_id"]: x for x in r["kept"]}
        assert kept[pid]["by"] == ["session:claude-code:sess-1"]
        assert pid in recalled(client, "dark roast coffee")

    def test_unproven_ownership_is_never_archived_on_a_guess(self, client, db):
        a = ingest(client, FACT_A, key="turn-1")
        s = GraphStore(db_path=db)
        try:
            # written before ownership was recorded: only an unproven marker
            legacy = s.add_node(Node(
                node_type=NodeType.FACT, label="legacy fact about the beta",
                content="legacy fact about the beta",
                source_type=SourceType.EXTRACTED),
                owner=("unproven:item:rest:turn-1", 0, 0))
            s.add_edge(Edge(edge_type=EdgeType.RELATED_TO,
                            source_node_id=a["context_node_id"],
                            target_node_id=legacy.node_id))
        finally:
            s.close()
        r = client.post(f"/v1/nodes/{a['context_node_id']}/archive").json()
        kept = {x["node_id"]: x for x in r["kept"]}
        assert kept[legacy.node_id]["reason"] == "unproven"
        assert node(db, legacy.node_id).invalidated_at is None

    def test_old_node_this_turn_merged_into_is_kept_as_unproven(
            self, client, db):
        """A node from before ownership was recorded keeps its unproven
        marker when a keyed turn later merges into it: who else wrote it
        is unknown, so it is kept."""
        a = ingest(client, FACT_A, key="turn-1")
        decision = by_label(db, "ship the beta on Friday")[0]
        s = GraphStore(db_path=db)
        try:
            s.record_provenance(decision.node_id, "unproven:", False, False)
        finally:
            s.close()
        r = client.post(f"/v1/nodes/{a['context_node_id']}/archive").json()
        kept = {x["node_id"]: x for x in r["kept"]}
        assert kept[decision.node_id]["reason"] == "unproven"
        assert node(db, decision.node_id).invalidated_at is None

    def test_guards_apply_to_the_units_other_stored_records(self, client, db):
        """An import stores each message verbatim beside the conversation.
        A pinned, curated or unproven message is kept like any other node;
        an unguarded one goes with the conversation."""
        a = ingest(client, FACT_A, key="turn-1")
        owner = ("item:rest:turn-1", 1, 1)
        s = GraphStore(db_path=db)
        try:
            def msg(label, **kw):
                return s.add_node(Node(
                    node_type=NodeType.FACT, label=label, content=label,
                    metadata={"verbatim": True, **kw.pop("metadata", {})},
                    **kw), owner=owner)
            pinned = msg("pinned message", pinned=True)
            curated = msg("curated message", metadata={"curated": True})
            unproven = msg("old message")
            s.record_provenance(unproven.node_id, "unproven:", False, False)
            plain = msg("plain message")
        finally:
            s.close()
        r = client.post(f"/v1/nodes/{a['context_node_id']}/archive").json()
        kept = {x["node_id"]: x["reason"] for x in r["kept"]}
        assert kept[pinned.node_id] == "pinned"
        assert kept[curated.node_id] == "curated"
        assert kept[unproven.node_id] == "unproven"
        live = live_ids(db)
        assert {pinned.node_id, curated.node_id, unproven.node_id} <= live
        assert plain.node_id not in live

    def test_pinned_curated_and_hand_added_are_kept(self, client, db):
        a = ingest(client, FACT_A, key="turn-1")
        decision = by_label(db, "ship the beta on Friday")[0]
        s = GraphStore(db_path=db)
        try:
            ctx = a["context_node_id"]
            pinned = s.add_node(Node(
                node_type=NodeType.FACT, label="pinned beta fact",
                content="pinned beta fact", pinned=True),
                owner=("item:rest:turn-1", 1, 1))
            curated = s.add_node(Node(
                node_type=NodeType.FACT, label="curated beta fact",
                content="curated beta fact", metadata={"curated": True}),
                owner=("item:rest:turn-1", 1, 1))
            hand = s.add_node(Node(
                node_type=NodeType.FACT, label="hand-added beta note",
                content="hand-added beta note"))
            s.add_edge(Edge(edge_type=EdgeType.RELATED_TO,
                            source_node_id=ctx, target_node_id=hand.node_id))
            entity = s.add_node(Node(
                node_type=NodeType.ENTITY, label="Beta", content="Beta"),
                owner=("item:rest:turn-1", 1, 1))
        finally:
            s.close()
        r = client.post(f"/v1/nodes/{ctx}/archive").json()
        kept = {x["node_id"]: x["reason"] for x in r["kept"]}
        assert kept[pinned.node_id] == "pinned"
        assert kept[curated.node_id] == "curated"
        assert kept[hand.node_id] == "hand_added"
        assert kept[entity.node_id] == "name_or_topic"
        live = live_ids(db)
        assert {pinned.node_id, curated.node_id, hand.node_id,
                entity.node_id} <= live
        assert decision.node_id not in live

    def test_nothing_is_deleted_or_forgotten(self, client, db):
        a = ingest(client, FACT_A, key="turn-1")
        s = GraphStore(db_path=db)
        try:
            before = {n.node_id: (n.label, n.content)
                      for n in s.list_nodes(limit=10000)}
            supp = s.list_suppressions(None)
        finally:
            s.close()
        client.post(f"/v1/nodes/{a['context_node_id']}/archive")
        s = GraphStore(db_path=db)
        try:
            after = {n.node_id: (n.label, n.content)
                     for n in s.list_nodes(limit=10000)}
            assert after == before
            assert s.list_suppressions(None) == supp
            ops = {e["op"] for e in s.get_all_audit()}
            assert "archive" in ops
            assert not ops & {"forget", "delete"}
        finally:
            s.close()

    def test_counts_match_the_database(self, client, db):
        a = ingest(client, FACT_A, key="turn-1")
        ingest(client, FACT_SHARED, key="turn-2")
        live_before = live_ids(db)
        r = client.post(f"/v1/nodes/{a['context_node_id']}/archive").json()
        changed = live_before - live_ids(db)
        assert {x["node_id"] for x in r["archived"]} == changed
        assert r["counts"]["archived"] == len(changed)
        assert r["counts"]["kept"] == len(r["kept"])

    def test_archive_is_idempotent(self, client, db):
        a = ingest(client, FACT_A, key="turn-1")
        first = client.post(f"/v1/nodes/{a['context_node_id']}/archive").json()
        s = GraphStore(db_path=db)
        try:
            audit = len(s.get_all_audit())
        finally:
            s.close()
        second = client.post(f"/v1/nodes/{a['context_node_id']}/archive").json()
        assert second == first
        s = GraphStore(db_path=db)
        try:
            assert len(s.get_all_audit()) == audit
        finally:
            s.close()

    def test_refuses_a_node_that_is_not_a_conversation(self, client, db):
        ingest(client, FACT_A, key="turn-1")
        decision = by_label(db, "ship the beta on Friday")[0]
        r = client.post(f"/v1/nodes/{decision.node_id}/archive")
        assert r.status_code == 409
        assert r.json()["detail"]["reason"] == "not_a_conversation"
        assert node(db, decision.node_id).invalidated_at is None

    def test_missing_node_is_404(self, client):
        assert client.post("/v1/nodes/nope/archive").status_code == 404
        assert client.post("/v1/nodes/nope/revive").status_code == 404

    def test_reread_of_the_same_turn_does_not_bring_it_back(self, client, db):
        a = ingest(client, FACT_A, key="turn-1")
        client.post(f"/v1/nodes/{a['context_node_id']}/archive")
        decision = by_label(db, "ship the beta on Friday")[0]
        ingest(client, FACT_A, key="turn-1")   # a re-sync of the same turn
        assert node(db, decision.node_id).invalidated_at is not None
        assert node(db, a["context_node_id"]).invalidated_at is not None


# ── Change 3: undo an archive over the API ──────────────────────────────

class TestRevive:
    def test_undo_restores_exactly_what_the_archive_took(self, client, db):
        a = ingest(client, FACT_A, key="turn-1")
        s = GraphStore(db_path=db)
        try:
            swept = s.add_node(Node(
                node_type=NodeType.FACT, label="old beta detail",
                content="old beta detail"), owner=("item:rest:turn-1", 1, 1))
            GraphOperations(s).invalidate_node(
                swept.node_id, reason="retention_archive",
                construct_id="scheduler:retention")
        finally:
            s.close()
        live_before = live_ids(db)
        recall_before = recalled(client, "ship the beta Friday coffee")

        client.post(f"/v1/nodes/{a['context_node_id']}/archive")
        r = client.post(f"/v1/nodes/{a['context_node_id']}/revive")
        assert r.status_code == 200, r.text
        body = r.json()

        assert live_ids(db) == live_before
        assert recalled(client, "ship the beta Friday coffee") == recall_before
        assert swept.node_id not in live_ids(db)
        left = {x["node_id"]: x["reason"] for x in body["left_archived"]}
        assert left[swept.node_id] == "retention_archive"
        n = node(db, a["context_node_id"])
        assert "_archived_with" not in n.metadata
        s = GraphStore(db_path=db)
        try:
            ops = [e["op"] for e in s.get_node_audit(a["context_node_id"])]
        finally:
            s.close()
        assert "archive" in ops and "revive" in ops

    def test_revive_is_idempotent(self, client, db):
        a = ingest(client, FACT_A, key="turn-1")
        client.post(f"/v1/nodes/{a['context_node_id']}/archive")
        first = client.post(f"/v1/nodes/{a['context_node_id']}/revive").json()
        s = GraphStore(db_path=db)
        try:
            audit = len(s.get_all_audit())
        finally:
            s.close()
        second = client.post(f"/v1/nodes/{a['context_node_id']}/revive").json()
        assert second == first
        s = GraphStore(db_path=db)
        try:
            assert len(s.get_all_audit()) == audit
        finally:
            s.close()

    def test_undo_brings_back_a_fact_another_archive_took(self, client, db):
        """Archive turn 1 (fact kept: turn 2 vouches), archive turn 2 (fact
        goes), undo turn 1: turn 1 vouches for the fact and is live again,
        so the fact is live again."""
        a = ingest(client, FACT_A, key="turn-1")
        b = ingest(client, FACT_SHARED, key="turn-2")
        pid = by_label(db, "dark roast coffee")[0].node_id
        client.post(f"/v1/nodes/{a['context_node_id']}/archive")
        client.post(f"/v1/nodes/{b['context_node_id']}/archive")
        assert pid not in live_ids(db)
        r = client.post(f"/v1/nodes/{a['context_node_id']}/revive").json()
        assert pid in {x["node_id"] for x in r["revived"]}
        assert pid in live_ids(db)
        assert node(db, b["context_node_id"]).invalidated_at is not None

    def test_revive_single_node(self, client, db):
        a = ingest(client, FACT_A, key="turn-1")
        decision = by_label(db, "ship the beta on Friday")[0]
        client.post(f"/v1/nodes/{decision.node_id}/invalidate",
                    json={"reason": "wrong"})
        r = client.post(f"/v1/nodes/{decision.node_id}/revive").json()
        assert [x["node_id"] for x in r["revived"]] == [decision.node_id]
        assert node(db, decision.node_id).invalidated_at is None
        assert node(db, a["context_node_id"]).invalidated_at is None

    def test_conversation_invalidated_the_old_way_is_archived_and_undone(
            self, client, db):
        """Sanctum today invalidates the turn on its own. Archiving it
        afterwards takes its dependents, and the undo brings all back."""
        a = ingest(client, FACT_A, key="turn-1")
        decision = by_label(db, "ship the beta on Friday")[0]
        client.post(f"/v1/nodes/{a['context_node_id']}/invalidate",
                    json={"reason": "message removed"})
        r = client.post(f"/v1/nodes/{a['context_node_id']}/archive").json()
        assert {a["context_node_id"], decision.node_id} <= {
            x["node_id"] for x in r["archived"]}
        client.post(f"/v1/nodes/{a['context_node_id']}/revive")
        assert {a["context_node_id"], decision.node_id} <= live_ids(db)


class TestRoutesAreGuarded:
    def test_mutation_auth_applies(self, db, monkeypatch):
        """Both routes sit behind the mutation gate like every other
        mutating route: a non-loopback caller without the token is refused."""
        from revien.daemon import server
        seen = []

        def deny(host, header):
            seen.append(host)
            from fastapi import HTTPException
            raise HTTPException(403, "no")
        monkeypatch.setattr(server, "require_mutation_auth", deny)
        with TestClient(create_app(db_path=db)) as c:
            assert c.post("/v1/nodes/x/archive").status_code == 403
            assert c.post("/v1/nodes/x/revive").status_code == 403
        assert len(seen) == 2


def test_module_works_without_the_daemon(tmp_path):
    """The same rule from Python, for the CLI and tests."""
    s = GraphStore(db_path=str(tmp_path / "m.db"))
    try:
        p = IngestionPipeline(s)
        out = p.ingest(IngestionInput(source_id="x", content=FACT_A,
                                      ingest_key="rest:turn-9"))
        r = ConversationArchive(s, GraphOperations(s)).archive(out.context_node_id)
        assert r["status"] == "archived"
        assert r["counts"]["archived"] >= 2
    finally:
        s.close()
