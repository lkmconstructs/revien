"""Facts-only recall (docs/RECALL_POLICY.md): what is current comes back on
every route, and how it came to be on none, without the owner's token."""

import json
from datetime import timedelta

import pytest

from revien.facts import CurrentFacts
from revien.graph.schema import Edge, EdgeType, Node, NodeType
from revien.ingestion.spoken import ASSISTANT, USER
from revien.recall_policy import (
    FACTS_ONLY, FULL, OwnerOnly, policy, set_policy, stored_policy,
)
from revien.reprimand import telling_off
from revien.retrieval.engine import RetrievalEngine
from tests.test_observations import DARK, DAY0, Memory

NOT_ANY_MORE = "I no longer drink dark roast."
REBUKE = "Stop suggesting dark roast, I don't drink it anymore."


class Facts(Memory):
    def __init__(self, path):
        super().__init__(path)
        self.token = set_policy(self.store, FACTS_ONLY,
                                assistant_names=("Orin",), person_names=("Maya",))
        self.engine = RetrievalEngine(self.store)
        self.engine.touch_on_recall = False

    def recall(self, query="dark roast", **kw):
        return self.engine.recall(query, top_n=20, now=DAY0, **kw).results

    @property
    def told(self):
        return sorted(r.content for r in self.recall()
                      if r.node_type != NodeType.ENTITY.value)

    def note(self, text, **kw):
        """A claim worded by nobody on record."""
        return self.store.add_node(Node(
            node_type=NodeType.FACT, label=text[:200], content=text, **kw)).node_id


@pytest.fixture
def m(tmp_path):
    mem = Facts(tmp_path / "f.db")
    yield mem
    mem.store.close()


# ── what comes back ───────────────────────────────────────────────────────

class TestWhatComesBack:
    def test_a_plain_fact_as_it_is_stored(self, m):
        m.say(DARK)
        assert m.told == [DARK]

    def test_after_a_correction_only_what_holds_now(self, m):
        for _ in range(10):
            m.say(DARK)
        m.say(NOT_ANY_MORE)
        assert m.told == [NOT_ANY_MORE]

    def test_what_took_its_place_is_found_through_the_old_words(self, m):
        """The old claim ranks, the new one is out of the first results."""
        m.say(DARK), m.say(NOT_ANY_MORE)
        old, = [r for r in m.recall(review=True, owner_token=m.token)
                if r.content == DARK]
        got = CurrentFacts(m.store).pick([old], 1)
        assert [r.content for r in got] == [NOT_ANY_MORE]
        assert got[0].node_id != old.node_id and got[0].label == NOT_ANY_MORE

    def test_neither_side_of_an_open_contradiction(self, m):
        for _ in range(10):
            m.say(DARK)
        m.say("I hate dark roast.")
        assert m.told == []

    def test_a_correction_nobody_can_date_settles_nothing(self, m):
        m.say(DARK), m.say(NOT_ANY_MORE, dated="mtime")
        assert m.told == []

    def test_a_contradiction_that_is_itself_over_is_no_objection(self, m):
        m.say("I hate dark roast."), m.say("I used to hate dark roast.")
        m.say(DARK)
        assert m.told == [DARK, "I used to hate dark roast."]

    def test_an_exception_and_its_rule(self, m):
        m.say(DARK), m.say("I hate dark roast when I'm sick.")
        assert m.told == ["I hate dark roast when I'm sick.", DARK]

    def test_an_edge_that_says_they_disagree(self, m):
        a, b = m.note("The dark roast is in the red tin."), m.note("Dark roast went into the blue jar.")
        assert len(m.told) == 2
        m.store.add_edge(Edge(edge_type=EdgeType.CONFLICTS_WITH, source_node_id=a, target_node_id=b))
        assert m.told == []

    @pytest.mark.parametrize("how", ["edge", "candidate"])
    def test_a_recorded_dispute_needs_no_word_in_common(self, m, how):
        a, b = m.note("The dark roast is in the red tin."), m.note("Everything went into the blue jar.")
        if how == "edge":
            m.store.add_edge(Edge(edge_type=EdgeType.CONTRADICTS, source_node_id=b, target_node_id=a))
        else:
            m.store.add_candidate(a, b, "candidate", "why", "trace")
        assert m.told == []
        quotes, standing = CurrentFacts(m.store).weigh([a])
        assert [standing[id(q)].status for q in quotes if q.claim_id == a] == ["unsettled"]
        m.store.delete_node(b)
        assert m.told == ["The dark roast is in the red tin."]

    def test_a_dispute_about_what_would_take_its_place(self, m):
        m.say(DARK), m.say(NOT_ANY_MORE), m.say("I prefer the blue jar for everything.")
        old, new = m.claims("love")[0], m.claims("longer")[0]
        m.store.add_edge(Edge(edge_type=EdgeType.CONFLICTS_WITH,
                              source_node_id=m.claims("jar")[0].node_id,
                              target_node_id=new.node_id))
        quotes, standing = CurrentFacts(m.store).weigh([old.node_id])
        assert {standing[id(q)].status for q in quotes if q.claim_id == new.node_id} == {"unsettled"}

    def test_a_dispute_with_something_that_is_over_is_none(self, m):
        a = m.note("The dark roast is in the red tin.")
        m.say("I prefer the old blue jar.")
        m.store.add_edge(Edge(edge_type=EdgeType.CONFLICTS_WITH, source_node_id=a,
                              target_node_id=m.claims("jar")[0].node_id))
        assert "The dark roast is in the red tin." not in m.told
        m.say("I no longer like the old blue jar.")
        assert "The dark roast is in the red tin." in m.told
        quotes, standing = CurrentFacts(m.store).weigh([a])
        assert [standing[id(q)].status for q in quotes if q.claim_id == a] == ["current"]

    def test_a_left_out_type_stays_out_of_what_takes_its_place(self, m):
        m.say(DARK)
        m.store.add_node(Node(node_type=NodeType.FACT, label=NOT_ANY_MORE, content=NOT_ANY_MORE,
                              recorded_at=DAY0 + timedelta(days=9),
                              metadata={"recorded_at_source": "capture"}))
        m.store._get_conn().execute("DELETE FROM said")
        assert m.told == [NOT_ANY_MORE]
        assert [r.content for r in m.recall(exclude_node_types=["fact"])
                if r.node_type != "entity"] == []

    def test_a_pair_that_waits_for_a_person_to_decide(self, m):
        a, b = m.note("The dark roast is in the red tin."), m.note("Dark roast went into the blue jar.")
        cid = m.store.add_candidate(a, b, "candidate", "why", "trace")
        assert m.told == []
        m.store.resolve_candidate(cid, "kept both")
        assert len(m.told) == 2

    def test_a_fragment_is_judged_by_its_sentence(self, m):
        """Extraction can store "love dark roast." of "I used to love it"."""
        ctx = m.store.add_node(Node(node_type=NodeType.CONTEXT, label="c",
                                    content="Hello there. I used to love dark roast. Bye."))
        a = m.note("love dark roast.")
        m.store.add_edge(Edge(edge_type=EdgeType.MENTIONED_BY, source_node_id=a,
                              target_node_id=ctx.node_id))
        assert m.told == ["I used to love dark roast."]

    def test_only_words_date_and_origin(self, m):
        a = m.note("The dark roast is in the red tin.",
                   metadata={"supersedes": "The dark roast is in the bin"})
        m.say("Dark roast is a topic. " + DARK)
        got = m.recall()
        assert any(r.node_id == a for r in got)
        assert all(r.path == [] and r.metadata == {} and not r.tensions
                   and r.observation is None and r.standing is None for r in got)
        assert not {r.node_type for r in got} & {"context", "topic", "skill"}

    def test_no_drafted_skill_comes_along(self, m, monkeypatch):
        import revien.retrieval.engine as engine
        monkeypatch.setattr(engine, "matching_proposals", lambda *a: [{"label": "x"}])
        assert m.engine.recall("dark roast").skill_proposals == []
        assert m.engine.recall("dark roast", review=True,
                               owner_token=m.token).skill_proposals

    def test_a_source_filter_holds_for_what_is_put_in_its_place(self, m):
        m.say(DARK), m.say(NOT_ANY_MORE)
        m.store._get_conn().execute(
            "UPDATE nodes SET origin_runtime = CASE WHEN content LIKE '%longer%' "
            "THEN 'hermes' ELSE 'codex' END")
        assert m.recall(source="codex") == []
        assert [r.content for r in m.recall(source="hermes")] == [NOT_ANY_MORE]


class TestWhoseWord:
    def test_a_models_note_is_no_match_for_the_persons_word(self, m):
        m.say(DARK), m.note("Maya doesn't like dark roast.")
        assert m.told == [DARK]

    def test_the_persons_word_ends_a_models_note(self, m):
        m.note("Maya prefers dark roast.", recorded_at=DAY0,
               metadata={"recorded_at_source": "capture"})
        m.say(NOT_ANY_MORE)
        assert m.told == [NOT_ANY_MORE]

    def test_a_note_that_something_changed_since_leaves_it_open(self, m):
        m.say(DARK)
        m.note("Maya no longer likes dark roast.", recorded_at=DAY0 + timedelta(days=9),
               metadata={"recorded_at_source": "capture"})
        assert m.told == []

    def test_a_note_about_somebody_else_changes_nothing(self, m):
        m.say(DARK)
        m.note("Maya's sister hates dark roast.")
        assert DARK in m.told


# ── reprimands ────────────────────────────────────────────────────────────

class TestReprimands:
    def test_left_out_with_the_fact_it_holds_and_the_old_one(self, m):
        m.say(DARK), m.say(REBUKE)
        assert m.told == []

    def test_said_cleanly_elsewhere_it_comes_back(self, m):
        m.say(DARK), m.say(REBUKE), m.say(NOT_ANY_MORE)
        assert m.told == [NOT_ANY_MORE]
        m.say("I really dislike burnt dark roast.")
        assert REBUKE not in m.told

    def test_the_clean_one_is_found_through_it(self, m):
        m.say(REBUKE), m.say(NOT_ANY_MORE)
        rude = m.claims("drink it")[0]
        result = [r for r in m.recall(review=True, owner_token=m.token)][0]
        result.node_id, result.node_type = rude.node_id, "preference"
        assert [r.content for r in CurrentFacts(m.store).pick([result], 1)] == [NOT_ANY_MORE]

    def test_a_label_written_by_something_else(self, m):
        m.store.add_node(Node(node_type=NodeType.FACT, content="The dark roast is in the tin.",
                              label="Stop asking where the dark roast is"))
        got, = [r for r in m.recall() if r.node_type == "fact"]
        assert got.label == got.content

    def test_a_vault_note_that_says_you(self, m):
        m.note("You should never grind dark roast too fine.", origin_runtime="obsidian")
        assert len(m.told) == 1
        m.note("You should never grind dark roast by hand.", origin_runtime="api")
        assert len(m.told) == 1

    def test_what_it_denies_is_all_it_denies(self, m):
        m.say("I love green tea."), m.say("I love dark roast.")
        m.say("Stop asking about green tea and me, I don't drink dark roast anymore.")
        assert m.told == []
        assert [r.content for r in m.recall("green tea")] == ["I love green tea."]
        rebuke, = [q for q in CurrentFacts(m.store).weigh(
            [m.claims("anymore")[0].node_id])[0] if "anymore" in q.text]
        assert CurrentFacts._denied(rebuke) == {"dark", "roast"}

    def test_nothing_is_cut_out_of_it(self, m):
        m.say("Orin, you keep forgetting that I prefer dark roast.")
        assert m.claims("dark roast") and m.told == []

    def test_a_statement_that_something_changed_is_a_fact(self, m):
        m.say("I don't drink dark roast any more.")
        assert m.told == ["I don't drink dark roast any more"]

    def test_an_entity_named_after_one(self, m):
        m.store.add_node(Node(node_type=NodeType.ENTITY, label="Dark roast",
                              content="Dark roast: Orin keeps getting this wrong"))
        assert m.recall() == []

    @pytest.mark.parametrize("text", [
        "Stop calling me Miss.", "You got it wrong again, I prefer tea.",
        "I already told you I don't eat meat.", "No, that's not what I said.",
        "Don't put emojis in my documents.", "Why do you keep doing that?",
        "Orin always forgets my sister's name.", "Is this ever going to work?", "Can you please stop apologising"])
    def test_the_person_telling_it_off(self, text):
        assert telling_off(text, True, ["Orin"])

    @pytest.mark.parametrize("text", [
        "Maya corrected me about the train time.", "I should not call her Miss.",
        "Never mention her brother.", "I misspelled Sam's name and Maya noticed.",
        "Going forward, give Linux commands only.", "Orin must keep answers short.",
        "Maya hates being interrupted with follow-up questions."])
    def test_a_note_about_how_to_behave(self, text):
        assert telling_off(text, False, ["Orin"])

    @pytest.mark.parametrize("text", [
        "I no longer eat meat.", "I stopped using Notepad.", "I don't like loud bars.",
        "Thank you, I never drink coffee after noon.", "Always use tabs over spaces.",
        "My brother never calls.", "The bakery, you know, burned down.", "I'll show you the garden, the roses are out."])
    def test_a_fact_of_the_persons(self, text):
        assert telling_off(text, True, ["Orin"]) is None

    @pytest.mark.parametrize("text", [
        "Maya no longer eats meat.", "Maya told me she used to live in Leeds.",
        "Maya's brother never calls.", "Maya works at a school."])
    def test_a_fact_in_a_note(self, text):
        assert telling_off(text, False, ["Orin"]) is None

    def test_a_document_says_you_to_any_reader(self):
        text = "You should never deploy on a Friday."
        assert telling_off(text, None) and not telling_off(text, None, to_assistant=False)

    def test_an_unknown_speaker_is_read_both_ways(self):
        assert telling_off("I should not call her Miss.", None)
        assert telling_off("Stop calling me Miss.", None)


# ── the policy ────────────────────────────────────────────────────────────

ASKING_FOR_MORE = [
    {"as_of": DAY0 + timedelta(days=1)}, {"include_invalidated": True},
    {"include_context": True}, {"include_tensions": True}, {"debug": True},
    {"review": True}]


class TestPolicy:
    def test_the_default_is_as_it_was(self, tmp_path):
        mem = Memory(tmp_path / "d.db")
        assert policy(mem.store).mode == FULL
        mem.say(DARK), mem.say("I hate dark roast.")
        got = RetrievalEngine(mem.store).recall("dark roast", top_n=9).results
        assert {DARK, "I hate dark roast."} <= {r.content for r in got}
        mem.store.close()

    @pytest.mark.parametrize("more", ASKING_FOR_MORE, ids=lambda d: next(iter(d)))
    def test_history_and_review_are_for_the_owner(self, m, more):
        m.say(DARK), m.say(NOT_ANY_MORE)
        for token in (None, "", "rvn-owner-guess", stored_policy(m.store).owner_hash):
            with pytest.raises(OwnerOnly):
                m.engine.recall("dark roast", owner_token=token, **more)
        assert m.engine.recall("dark roast", owner_token=m.token, **more).results

    def test_the_token_alone_changes_nothing(self, m):
        m.say(DARK), m.say(NOT_ANY_MORE)
        assert [r.content for r in m.recall(owner_token=m.token)
                if r.node_type != "entity"] == [NOT_ANY_MORE]

    def test_changing_it_needs_the_token(self, m):
        for token in (None, "x"):
            with pytest.raises(OwnerOnly):
                set_policy(m.store, FULL, token)
        assert set_policy(m.store, FULL, m.token) is None
        assert policy(m.store).mode == FULL
        assert stored_policy(m.store).assistant_names == ("Orin",)
        with pytest.raises(OwnerOnly):  # still theirs, once made
            set_policy(m.store, FACTS_ONLY)

    def test_the_token_is_not_kept(self, m):
        assert m.token not in "\n".join(m.store._get_conn().iterdump())

    def test_the_environment_only_tightens(self, m, tmp_path, monkeypatch):
        monkeypatch.setenv("REVIEN_RECALL_MODE", "full")
        assert policy(m.store).facts_only
        other = Memory(tmp_path / "o.db")
        monkeypatch.setenv("REVIEN_RECALL_MODE", "facts_only")
        assert policy(other.store).facts_only
        with pytest.raises(OwnerOnly):  # nobody holds a token for it
            RetrievalEngine(other.store).recall("x", review=True, owner_token="x")
        other.store.close()

    def test_a_typo_is_refused(self, m, monkeypatch):
        monkeypatch.setenv("REVIEN_RECALL_MODE", "factsonly")
        with pytest.raises(ValueError):
            RetrievalEngine(m.store)

    def test_a_mode_this_version_does_not_know_is_the_strict_one(self, m):
        m.store.set_meta("recall_policy", json.dumps({"mode": "newer"}))
        assert policy(m.store).facts_only

    def test_replacing_the_graph_keeps_it(self, m):
        m.store.import_graph(m.store.export_graph(), mode="replace")
        assert policy(m.store).facts_only

    def test_review_says_how_each_stands_and_why(self, m):
        m.say(DARK), m.say(NOT_ANY_MORE), m.say(REBUKE)
        m.say("I love green tea with dark roast ice."), m.say("I hate green tea with dark roast ice.")
        got = {r.content: r.standing for r in m.recall(review=True, owner_token=m.token)
               if r.standing}
        assert got[DARK]["status"] == "superseded"
        assert NOT_ANY_MORE in {b["quote"] for b in got[DARK]["because"]}
        assert got[NOT_ANY_MORE]["status"] == "current"
        assert got["I love green tea with dark roast ice."]["status"] == "unsettled"


class TestForgetting:
    def test_a_forgotten_fact_does_not_come_back_through_this(self, m):
        from revien.forget.engine import ForgetEngine
        m.say(DARK), m.say(NOT_ANY_MORE)
        ForgetEngine(m.store).forget(m.claims("no longer")[0].node_id, everywhere=True)
        assert m.told == [DARK]
        assert "no longer drink" not in "\n".join(m.store._get_conn().iterdump())
        assert "no longer" not in repr(m.recall(review=True, owner_token=m.token))

    def test_recall_writes_no_wording(self, m):
        m.say(DARK), m.say(REBUKE)
        before = m.dump("nodes", "edges", "said", "observations", "store_meta", "audit_log")
        m.recall(), m.recall(review=True, owner_token=m.token)
        assert m.dump(*before) == before


# ── every way in ──────────────────────────────────────────────────────────

@pytest.fixture
def full_of_history(m):
    m.say(DARK), m.say(DARK), m.say(NOT_ANY_MORE), m.say(REBUKE)
    m.say("I love green tea."), m.say("I hate green tea.")
    m.observe()
    return m


#: What must not be readable without the token.
KEPT_BACK = ("love dark roast", "Stop suggesting", "green tea", "superseded", "conflict")


def clean(text):
    assert not [k for k in KEPT_BACK if k.lower() in text.lower()], text


class TestEveryRoute:
    @pytest.fixture
    def client(self, full_of_history, tmp_path):
        from fastapi.testclient import TestClient
        from revien.daemon.server import create_app
        with TestClient(create_app(db_path=str(tmp_path / "f.db"))) as c:
            c.m = full_of_history
            yield c

    @pytest.mark.parametrize("fmt", ["json", "toon"])
    def test_rest_recall(self, client, fmt):
        got = client.post("/v1/recall", json={
            "query": "dark roast", "top_n": 20, "format": fmt, "include_observations": True})
        assert got.status_code == 200 and "no longer drink dark roast" in got.text
        clean(got.text)
        clean(client.post("/v1/recall", json={"query": "tea", "format": fmt}).text.replace(
            '"query":"tea"', ""))

    @pytest.mark.parametrize("more", [
        {"as_of": "2026-01-02"}, {"include_invalidated": True}, {"include_context": True},
        {"include_tensions": True}, {"review": True}], ids=lambda d: next(iter(d)))
    def test_rest_recall_asking_for_more(self, client, more):
        body = {"query": "dark roast", **more}
        for headers in ({}, {"X-Revien-Owner": "guess"}, {"Authorization": f"Bearer {client.m.token}"}):
            got = client.post("/v1/recall", json=body, headers=headers)
            assert got.status_code == 403
            clean(got.text)
        assert client.post("/v1/recall", json=body, headers={
            "X-Revien-Owner": client.m.token}).status_code == 200

    def test_no_mode_in_the_request_changes_it(self, client):
        got = client.post("/v1/recall", json={
            "query": "dark roast", "recall_mode": "full", "mode": "full",
            "owner_token": client.m.token})
        clean(got.text)

    def test_every_other_route_is_closed(self, client):
        """Goes by the app's own list of routes, so a new one is tried too."""
        from revien.daemon.server import _OPEN_UNDER_FACTS_ONLY
        node = client.m.claims()[0].node_id
        tried = 0
        for route in client.app.routes:
            path = route.path.replace("{node_id}", node)
            if path in _OPEN_UNDER_FACTS_ONLY:
                continue
            for method in route.methods - {"HEAD", "OPTIONS"}:
                for p in (path, path + "/"):
                    got = client.request(method, p, json={}, follow_redirects=True)
                    assert got.status_code == 403, (method, p, got.status_code)
                    clean(got.text)
                tried += 1
        assert tried > 30
        for path in ("/v1/graph", "/v1/tensions", "/v1/observations", "/v1/export",
                     f"/v1/nodes/{node}", f"/v1/nodes/{node}/lineage"):
            assert client.get(path, headers={
                "X-Revien-Owner": client.m.token}).status_code == 200, path

    def test_judging_a_recall_shows_no_stored_label(self, client, monkeypatch):
        monkeypatch.setenv("REVIEN_USAGE", "shadow")
        for node in client.m.store.list_nodes(limit=999):
            client.m.store.update_node(node.node_id, label="I love dark roast")
        got = client.post("/v1/recall", json={"query": "dark roast", "receipt": True}).json()
        said = client.post("/v1/usage/observe", json={
            "recall_id": got["recall_id"], "answer": "You no longer drink dark roast."})
        assert said.status_code == 200 and said.json()["judgments"]
        clean(said.text)

    def test_open_routes_show_no_memory(self, client):
        for path in ("/v1/health", "/v1/semantic/status"):
            got = client.get(path)
            assert got.status_code == 200
            clean(got.text)
        got = client.post("/v1/ingest", json={"source_id": "x", "content": "I love dark roast beans."})
        assert got.status_code == 200
        clean(got.text)

    def test_mcp(self, full_of_history):
        pytest.importorskip("mcp")
        import asyncio
        from revien.mcp_server import build_mcp_server
        m = full_of_history
        server = build_mcp_server(engine=m.engine, pipeline=m.pipeline)

        def call(**kw):
            res = asyncio.run(server.call_tool("revien_recall", {"query": "dark roast", **kw}))
            return (res[0] if isinstance(res, tuple) else res)[0].text
        assert "no longer drink dark roast" in call()
        clean(call())
        clean(call(include_observations=True))
        for more in ({"as_of": "2026-01-02"}, {"include_context": True}):
            with pytest.raises(Exception) as e:
                call(**more)
            assert "owner" in str(e.value)
            clean(str(e.value))
        tools = asyncio.run(server.list_tools())
        assert {t.name for t in tools} == {"revien_recall", "revien_store"}
        assert not [p for t in tools for p in t.inputSchema["properties"]
                    if "owner" in p or "mode" in p or "review" in p]

    def test_hermes(self, full_of_history):
        import queue
        import threading
        from revien.hermes_provider import RevienMemoryProvider
        m = full_of_history
        p = object.__new__(RevienMemoryProvider)  # __init__ needs the Hermes SDK
        p._db_path, p._session_id, p._store = m.store.db_path, "", m.store
        p._pipeline, p._engine = m.pipeline, m.engine
        p._sync_queue, p._sync_worker = queue.Queue(), None
        p._worker_lock = threading.Lock()
        for text in (p.prefetch("dark roast"), json.dumps(p._tool_recall("dark roast", 20))):
            assert "no longer drink dark roast" in text
            clean(text)

    def test_langchain_and_ollama(self, full_of_history, tmp_path):
        from revien.adapters.langchain_adapter import RevienMemory
        from revien.adapters.ollama_adapter import OllamaAdapter
        chain = object.__new__(RevienMemory)  # __init__ needs langchain-core
        chain._retrieval_engine, chain.top_n, chain.min_score = full_of_history.engine, 10, 0.0
        ollama = OllamaAdapter(graph_path=str(tmp_path / "f.db"))
        for text in (chain.load_memory_variables({"input": "dark roast"})["history"],
                     ollama.get_context_for_prompt("dark roast")):
            assert "no longer drink dark roast" in text
            clean(text)
        ollama.close()

    def test_cli(self, full_of_history, tmp_path, monkeypatch):
        import click
        from click.testing import CliRunner
        from revien.cli import _OPEN_UNDER_FACTS_ONLY, main
        m, db = full_of_history, str(tmp_path / "f.db")
        monkeypatch.delenv("REVIEN_OWNER_TOKEN", raising=False)
        run = lambda *a, **env: CliRunner().invoke(main, [*a, "--db", db], env=env)
        for extra in ((), ("--json-output",), ("--format", "toon"), ("--observations",)):
            out = run("recall", "dark roast", "--top", "20", *extra).output
            assert "no longer drink dark roast" in out
            clean(out)
        for extra in (("--as-of", "2026-01-02"), ("--review",)):
            out = run("recall", "dark roast", *extra)
            assert out.exit_code == 1
            clean(out.output)
            assert run("recall", "dark roast", *extra, REVIEN_OWNER_TOKEN=m.token).exit_code == 0

        def commands(group, prefix=""):
            for name, cmd in group.commands.items():
                if isinstance(cmd, click.Group):
                    yield from commands(cmd, f"{prefix}{name} ")
                else:
                    yield prefix + name, cmd
        every = dict(commands(main))
        assert _OPEN_UNDER_FACTS_ONLY - set(every) <= {"sync"}
        tried = 0
        for name, cmd in every.items():
            if name in _OPEN_UNDER_FACTS_ONLY or not any(p.name == "db" for p in cmd.params):
                continue
            args = [str(tmp_path / "f.db") if isinstance(p.type, click.Path) else "x"
                    for p in cmd.params if isinstance(p, click.Argument) and p.required]
            out = run(*name.split(), *args)
            assert out.exit_code != 0 and "owner" in out.output, (name, out.output)
            clean(out.output)
            tried += 1
        assert tried >= 12
        assert "love dark roast" in run("observations", REVIEN_OWNER_TOKEN=m.token).output

    def test_cli_recall_mode(self, tmp_path, monkeypatch):
        from click.testing import CliRunner
        from revien.cli import main
        monkeypatch.delenv("REVIEN_OWNER_TOKEN", raising=False)
        db = ("--db", str(tmp_path / "n.db"))
        run = lambda *a, **env: CliRunner().invoke(main, ["recall-mode", *a, *db], env=env)
        assert "full" in run().output and "not made yet" in run().output
        out = run("facts_only", "--assistant-name", "Orin").output
        token = next(l for l in out.splitlines() if l.startswith("rvn-owner-"))
        assert token not in run().output and "facts_only" in run().output
        assert run("full").exit_code == 1
        assert run("full", REVIEN_OWNER_TOKEN=token).exit_code == 0
        assert "full" in run().output
