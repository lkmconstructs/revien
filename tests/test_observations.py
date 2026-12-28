"""Observations (docs/OBSERVATIONS.md): each rule of the document has a test
here that fails when the code guarding it is removed."""

from datetime import datetime, timedelta, timezone

import pytest

from revien.consolidate import Consolidator
from revien.graph.archive import ConversationArchive
from revien.graph.operations import GraphOperations
from revien.graph.schema import Edge, EdgeType, NodeType
from revien.graph.store import GraphStore
from revien.ingestion.extractor import RuleBasedExtractor
from revien.ingestion.pipeline import IngestionInput, IngestionPipeline
from revien.ingestion.spoken import ASSISTANT, USER, compose, said_by
from revien.observations import Observer, Quote, _opposed, meaning, supports
from revien.retrieval.engine import RetrievalEngine

DAY0 = datetime(2026, 1, 1, 9, tzinfo=timezone.utc)
DARK = "I love dark roast."


class Memory:
    """A store, and people talking into it."""

    def __init__(self, path):
        self.store = GraphStore(db_path=str(path))
        self.ops = GraphOperations(self.store)
        self.pipeline = IngestionPipeline(self.store, extractor=RuleBasedExtractor())
        self.n = 0

    def say(self, *lines, day=None, who=USER, chat=None, dated="content"):
        """One conversation. ``day``: when; None: a day after the last one."""
        self.n += 1
        day = self.n if day is None else day
        text = compose((f"{who.capitalize()}: ", x, who) for x in lines)
        out = self.pipeline.ingest(IngestionInput(
            source_id=f"c{self.n}", content=text, ingest_key=f"k{self.n}",
            session_key=chat, timestamp=DAY0 + timedelta(days=day),
            timestamp_source=dated))
        return out.context_node_id

    def observe(self, **kw):
        return Observer(self.store, **kw).observe()

    def seen(self, **kw):
        return Observer(self.store, **kw).list()

    @property
    def one(self):
        found = self.seen()
        assert len(found) == 1, [o.text() for o in found]
        return found[0]

    def dump(self, *tables):
        conn = self.store._get_conn()
        return {t: conn.execute(f"SELECT * FROM {t} ORDER BY rowid").fetchall()
                for t in tables}

    def claims(self, text=""):
        return [n for n in self.store.list_nodes(limit=9999)
                if n.node_type is NodeType.PREFERENCE and text in n.content]


@pytest.fixture
def m(tmp_path):
    mem = Memory(tmp_path / "m.db")
    yield mem
    mem.store.close()


# ── the count ─────────────────────────────────────────────────────────────

class TestCount:
    def test_it_is_the_number_of_live_conversations(self, m):
        a, _, _ = m.say(DARK), m.say(DARK), m.say(DARK)
        m.observe()
        assert (m.one.statement.text, m.one.count) == (DARK, 3)
        archive = ConversationArchive(m.store, m.ops)
        archive.archive(a)
        assert m.one.count == 2
        archive.revive(a)
        assert m.one.count == 3

    def test_an_assistants_repetition_is_not_support(self, m):
        m.say(DARK)
        for _ in range(9):
            m.say("I love dark roast.", who=ASSISTANT)
        m.observe()
        assert m.seen() == []

    def test_an_unknown_speaker_is_not_support(self, m):
        m.say(DARK)
        for i in range(3):
            m.pipeline.ingest(IngestionInput(source_id=f"u{i}", content=f"User: {DARK}"))
        report = m.observe()
        assert m.seen() == [] and report.formed == []

    def test_one_conversation_is_not_an_observation(self, m):
        m.say(DARK, "Yes. I prefer dark roast.", DARK)
        assert m.observe().formed == []

    def test_turns_of_one_chat_count_once(self, m):
        for _ in range(10):
            m.say(DARK, chat="the same chat")
        assert m.observe().formed == []
        m.say(DARK, chat="another chat")
        m.observe()
        assert m.one.count == 2

    def test_unproven_ownership_is_not_support(self, m):
        ids = [m.say(DARK), m.say(DARK), m.say(DARK)]
        m.observe()
        m.store._get_conn().execute(
            "UPDATE node_provenance SET unit_id = 'unproven:' || unit_id "
            "WHERE node_id = ?", (ids[0],))
        assert m.one.count == 2

    def test_a_guess_that_agrees_with_a_guess_is_no_proof(self, m):
        for _ in range(3):
            m.say(DARK)
        m.observe()
        m.store._get_conn().execute(
            "UPDATE node_provenance SET unit_id = 'unproven:' || unit_id")
        assert m.seen() == []

    def test_a_question_is_not_a_statement(self, m):
        m.say(DARK)
        m.say("Do you think I like dark roast?")
        assert m.observe().formed == []

    def test_somebody_elses_taste_is_not_theirs(self, m):
        m.say(DARK)
        m.say("My kids love dark roast.")
        assert m.observe().formed == []

    def test_more_specific_supports_less_specific_and_not_back(self, m):
        m.say(DARK), m.say(DARK), m.say("I love smoky dark roast.")
        m.observe()
        assert (m.one.statement.text, m.one.count) == (DARK, 3)
        smoky, dark = meaning("I love smoky dark roast."), meaning(DARK)
        assert supports(smoky, dark) and not supports(dark, smoky)
        no, no_coffee = meaning("I don't like dark roast coffee."), meaning("I don't like coffee.")
        assert supports(no_coffee, no) and not supports(no, no_coffee)

    def test_a_shared_word_is_not_the_same_thing(self, m):
        """Coffee cake is no coffee: it neither supports, contradicts nor
        corrects a word about coffee."""
        m.say("I love strong coffee."), m.say("I love strong coffee.")
        m.say("I love strong coffee cake.")
        m.say("I no longer like strong coffee cake.")
        m.observe()
        o = m.one
        assert (o.statement.text, o.count, o.contested) == ("I love strong coffee.", 2, False)
        assert not o.corrected and len(o.also) == 2

    def test_the_floor(self, m, monkeypatch):
        m.say(DARK), m.say(DARK)
        monkeypatch.setenv("REVIEN_OBSERVATION_FLOOR", "3")
        assert m.observe().formed == []
        monkeypatch.delenv("REVIEN_OBSERVATION_FLOOR")
        assert len(m.observe().formed) == 1


# ── their own words ───────────────────────────────────────────────────────

class TestWords:
    def test_the_statement_is_the_whole_sentence_they_said(self, m):
        for _ in range(2):
            m.say("Hi there. In the morning I like strong coffee. Bye now.")
        m.observe()
        assert m.one.statement.text == "In the morning I like strong coffee."

    def test_a_qualifier_is_never_counted_for_the_plain_statement(self, m):
        m.say("I like strong coffee."), m.say("I like strong coffee.")
        for _ in range(3):
            m.say("I like strong coffee in the morning.")
        m.observe()
        o = m.one
        assert (o.statement.text, o.count) == ("I like strong coffee in the morning.", 3)
        assert [(q.text, n) for q, n in o.also] == [("I like strong coffee.", 2)]

    @pytest.mark.parametrize("a,b", [
        ("I like strong coffee in the morning.", "In the morning, I like strong coffee."),
        ("I like strong coffee in the morning.", "In the morning I like strong coffee"),
        ("I love dark roasts!", "I prefer dark roast."),
        ("I don’t like dark roast.", "I hate dark roast."),
    ])
    def test_the_same_said_differently(self, a, b):
        assert supports(meaning(a), meaning(b)) and supports(meaning(b), meaning(a))

    @pytest.mark.parametrize("text", [
        "I can't live without coffee.", "I love coffee, but not the dark one.",
        "I loved it but now I hate it.", "I haven't stopped drinking dark roast.",
        "I almost gave up coffee.", "I no longer hate coffee.", "I thought I no longer liked coffee."])
    def test_a_sentence_that_is_not_plain_is_shown_and_never_counted(self, text):
        assert meaning(text).unclear

    def test_what_is_not_plain_forms_nothing(self, m):
        for _ in range(3):
            m.say("I love coffee, but not the dark one.")
        assert m.observe().formed == []

    def test_no_wording_is_stored(self, m):
        m.say(DARK), m.say(DARK)
        before = m.dump("nodes", "edges", "audit_log", "node_provenance", "said")
        m.observe()
        assert m.dump(*before) == before  # and every claim is untouched
        rows = m.dump("observations", "observation_claims")
        assert all(rows.values()) and "roast" not in repr(rows)


# ── when they disagree with themselves ────────────────────────────────────

class TestDisagreement:
    def ten(self, m):
        for _ in range(10):
            m.say(DARK)

    @pytest.mark.parametrize("change", [
        "I don't drink dark roast any more.", "I no longer like dark roast.",
        "I used to love dark roast."])
    def test_a_correction_outweighs_ten_mentions(self, m, change):
        self.ten(m)
        m.say(change)
        m.observe()
        o = m.one
        assert (o.statement.text, o.count, o.contested) == (change, 1, False)
        assert {q.text for q in o.corrected} == {DARK}

    def test_a_bare_contradiction_settles_nothing_however_recent(self, m):
        self.ten(m)
        m.say("I hate dark roast.")
        m.observe()
        o = m.one
        assert (o.statement.text, o.count, o.contested) == (DARK, 10, True)
        assert [q.text for q in o.against] == ["I hate dark roast."]

    def test_an_exception_stands_beside_the_statement(self, m):
        self.ten(m)
        m.say("I hate dark roast when I'm sick.")
        m.observe()
        o = m.one
        assert (o.statement.text, o.count, o.contested) == (DARK, 10, False)
        assert [q.text for q, _ in o.also] == ["I hate dark roast when I'm sick."]

    def test_a_correction_whose_date_is_unknown_settles_nothing(self, m):
        self.ten(m)
        m.say("I don't drink dark roast any more.", dated="mtime")
        m.observe()
        assert (m.one.statement.text, m.one.contested) == (DARK, True)

    def test_an_older_correction_does_not_beat_newer_words(self, m):
        m.say("I don't drink dark roast any more.", day=0)
        self.ten(m)
        m.observe()
        o = m.one
        assert (o.statement.text, o.count, o.contested) == (DARK, 10, True)

    def test_in_one_conversation_the_order_of_the_words_decides(self, m):
        m.say(DARK)
        m.say(DARK, "I don't drink dark roast any more.")
        m.observe()
        o = m.one
        assert o.statement.text == "I don't drink dark roast any more."
        assert not o.contested and [q.text for q in o.corrected] == [DARK, DARK]

    def test_where_somebody_else_lives_disagrees_with_nothing(self):
        def said(text):
            return Quote(text=text, claim_id=text, context_id=text, conversation=text,
                         said_at=None, place=0, live=True, means=meaning(text))
        here = said("I live in Oslo.")
        assert _opposed(said("I moved to Rome."), here, frozenset())
        assert not _opposed(said("My sister moved to Rome."), here, frozenset())

    def test_a_forgotten_correction_lets_the_old_words_lead_again(self, m):
        """Defined behaviour: Revien keeps no trace of what was forgotten, so
        nothing is left to say that the ten were ever corrected."""
        from revien.forget.engine import ForgetEngine
        self.ten(m)
        m.say("I don't drink dark roast any more.")
        m.observe()
        assert "any more" in m.one.statement.text
        ForgetEngine(m.store).forget(m.claims("any more")[0].node_id)
        assert (m.one.statement.text, m.one.count) == (DARK, 10)
        assert "any more" not in m.one.text()

    def test_an_edge_that_says_they_disagree_is_carried(self, m):
        m.say(DARK), m.say(DARK), m.say("I love dark roast chicken.")
        a, b = m.claims("roast.")[0], m.claims("chicken")[0]
        m.store.add_edge(Edge(edge_type=EdgeType.CONFLICTS_WITH,
                              source_node_id=a.node_id, target_node_id=b.node_id))
        m.observe()
        assert [q.text for q in m.one.against] == ["I love dark roast chicken."]


# ── the evidence goes ─────────────────────────────────────────────────────

class TestEvidenceGoes:
    def test_a_forgotten_quote_is_replaced_by_one_that_survives(self, m):
        from revien.forget.engine import ForgetEngine
        m.say(DARK), m.say(DARK), m.say(DARK)
        for t in ("I prefer dark roast from the corner shop.",) * 2:
            m.say(t)
        m.observe()
        lead = m.one.statement
        assert lead.text == DARK
        ForgetEngine(m.store).forget(lead.claim_id, everywhere=True)
        assert m.one.statement.text == "I prefer dark roast from the corner shop."
        dump = "\n".join(m.store._get_conn().iterdump())
        assert "love dark roast" not in dump

    def test_it_dissolves_when_too_little_is_left_and_returns(self, m):
        a, _ = m.say(DARK), m.say(DARK)
        m.observe()
        archive = ConversationArchive(m.store, m.ops)
        archive.archive(a)
        assert m.seen() == []
        assert m.observe().dissolved == []
        archive.revive(a)
        assert m.one.count == 2

    def test_a_superseded_claim_leaves(self, m):
        m.say(DARK), m.say(DARK)
        m.observe()
        m.ops.invalidate_node(m.claims()[0].node_id, reason="superseded")
        assert m.seen() == []

    def test_a_group_with_nothing_left_is_removed(self, m):
        a, b = m.say(DARK), m.say(DARK)
        m.observe()
        m.store.delete_node(a), m.store.delete_node(b)
        assert len(m.observe().dissolved) == 1
        assert not any(m.dump("observations", "observation_claims").values())


# ── the pass ──────────────────────────────────────────────────────────────

class TestPass:
    def test_nothing_runs_unless_asked(self, m):
        m.say(DARK), m.say(DARK)
        report = Consolidator(m.store, m.ops).run().to_dict()
        assert "observe" not in report and m.store.list_observations() == []
        report = Consolidator(m.store, m.ops).run(observe=True).to_dict()
        assert len(report["observe"]["formed"]) == 1

    def test_a_second_run_writes_nothing(self, m):
        for t in (DARK, DARK, "I prefer green tea.", "I prefer green tea.",
                  "I love smoky dark roast."):
            m.say(t)
        assert len(m.observe().formed) == 2
        m.store._commit(m.store._get_conn())
        writes = m.store._get_conn().total_changes
        again = m.observe()
        assert (again.formed, again.changed, again.dissolved) == ([], [], [])
        assert m.store._get_conn().total_changes == writes

    def test_new_evidence_joins_the_group_it_has(self, m):
        m.say(DARK), m.say(DARK)
        oid, = m.observe().formed
        m.say("I really enjoy a smoky, slow dark roast.")
        report = m.observe()
        assert (report.formed, report.changed) == ([], [oid])

    def test_a_dismissed_group_stays_dismissed(self, m):
        m.say(DARK), m.say(DARK)
        oid, = m.observe().formed
        assert m.store.dismiss_observation(oid)
        assert m.seen() == [] and m.observe().formed == []
        m.store.dismiss_observation(oid, False)
        assert m.one.count == 2

    def test_a_promise_is_no_observation(self, m):
        for _ in range(3):
            m.say("I'll review the pull request tomorrow.")
        assert [n for n in m.store.list_nodes(limit=99) if n.node_type is NodeType.ACTION]
        assert m.observe().formed == []

    def test_unrelated_things_stay_apart(self, m):
        for t in (DARK, "I love dark chocolate.", "I prefer tabs over spaces."):
            m.say(t), m.say(t)
        m.observe()
        assert sorted(o.statement.text for o in m.seen()) == sorted(
            [DARK, "I love dark chocolate.", "I prefer tabs over spaces."])

    def test_two_names_for_one_thing_are_one_word(self, m):
        m.say("I love New York pizza."), m.say("I love NYC pizza.")
        assert m.observe().formed == []
        from revien.graph.schema import Node
        a, b = (m.store.add_node(Node(node_type=NodeType.ENTITY, label=x, content=x))
                for x in ("New York", "NYC"))
        m.store.add_edge(Edge(edge_type=EdgeType.ALIAS_OF,
                              source_node_id=a.node_id, target_node_id=b.node_id))
        m.observe()
        assert m.one.count == 2 and "NYC" in m.one.statement.text

    def test_a_paraphrase_is_shown_and_never_counted(self, m):
        m.say(DARK), m.say(DARK), m.say("I enjoy a bold cup.")
        bold = m.claims("bold")[0].node_id

        class Close:
            is_enabled = True
            def find_similar(self, text, top_k=8):
                return [(bold, 0.95)]
        Observer(m.store, semantic=Close()).observe()
        o = m.one
        assert o.count == 2
        assert [(q.text, n) for q, n in o.also] == [("I enjoy a bold cup.", 1)]


# ── recall ────────────────────────────────────────────────────────────────

class TestRecall:
    @pytest.fixture
    def full(self, m):
        for t in (DARK, "I love smoky dark roast.", DARK, "I prefer green tea leaves.",
                  "I love dark roast from the corner shop."):
            m.say(t)
        return m

    def ask(self, m, top_n=10, **kw):
        engine = RetrievalEngine(m.store)
        engine.touch_on_recall = False
        return engine.recall("dark roast tea", top_n=top_n, now=DAY0, **kw).results

    def test_off_by_default_and_then_nothing_changes(self, full):
        key = lambda rs: [(r.node_id, r.content, r.score, r.observation) for r in rs]
        before = key(self.ask(full))
        full.observe()
        assert key(self.ask(full)) == before
        assert all(r[3] is None for r in before)

    def test_it_takes_one_slot_and_loses_nothing(self, full):
        plain = {r.node_id for r in self.ask(full)}
        full.observe()
        got = self.ask(full, include_observations=True)
        o, = [r.observation for r in got if r.observation]
        assert (o.statement.text, o.count) == (DARK, 3)
        assert len(got) < len(plain)
        assert plain == {r.node_id for r in got} | (o.claim_ids & plain)
        assert "I love dark roast from the corner shop." in o.text()
        assert "I love smoky dark roast." in o.text()

    def test_what_there_is_no_room_for_keeps_its_place(self, m):
        kinds = ("smoky", "Kenyan", "nutty", "fruity", "Colombian", "burnt",
                 "expensive", "Ethiopian")
        m.say(DARK), m.say(DARK)
        for i, k in enumerate(kinds):
            m.say(f"I really {'like love enjoy'.split()[i % 3]} the "
                  f"{k * (i + 1)} dark roast.")
        m.observe()
        assert m.one.count == 10
        plain = {r.node_id: r.content for r in self.ask(m, top_n=30)}
        got = self.ask(m, include_observations=True, top_n=30)
        text = "\n".join(r.content for r in got)
        assert len(got) < len(plain) > 7
        assert all(c in text for c in plain.values())

    def test_a_claims_own_words_come_first(self, m):
        """Dedup keeps one claim for these, worded as the first was. That is
        what plain recall shows, so that is not what there is no room for."""
        m.say(DARK), m.say(DARK)
        for how in ("really do love", "love", "truly love", "do love", "like",
                    "really like", "enjoy"):
            m.say(f"I {how} a good, properly smoky dark roast.")
        m.observe()
        o, = [r.observation for r in self.ask(m, include_observations=True)
              if r.observation]
        assert len(m.claims()) == 2 and "really do love" in o.text()

    def test_a_dismissed_one_is_not_recalled(self, full):
        oid, = full.observe().formed
        full.store.dismiss_observation(oid)
        assert not any(r.observation for r in self.ask(full, include_observations=True))

    def test_not_for_the_past(self, full):
        full.observe()
        got = self.ask(full, include_observations=True, as_of=DAY0 + timedelta(days=99))
        assert not any(r.observation for r in got)

    def test_a_source_filter_covers_the_evidence(self, m):
        for i, runtime in enumerate(("codex", "codex", "hermes")):
            m.pipeline.ingest(IngestionInput(
                source_id=f"s{i}", content=said_by(USER, DARK), origin_runtime=runtime,
                ingest_key=f"s{i}", session_key=f"s{i}"))
        m.observe()
        o, = [r.observation for r in self.ask(
            m, include_observations=True, source="codex") if r.observation]
        assert o.count == 2

    def test_a_model_is_not_given_the_count(self, full):
        full.observe()
        o = full.seen()[0]
        assert o.to_dict()["count"] == 3
        blind = o.to_dict(count=False)
        assert "count" not in repr(blind)


# ── the faces ─────────────────────────────────────────────────────────────

class TestFaces:
    def test_rest(self, m, tmp_path):
        from fastapi.testclient import TestClient
        from revien.daemon.server import create_app
        with TestClient(create_app(db_path=str(tmp_path / "r.db"))) as c:
            for i in range(2):
                c.post("/v1/ingest", json={
                    "source_id": f"s{i}", "speaker": "user", "content": DARK,
                    "ingest_key": f"s{i}"})
            assert c.get("/v1/observations").json()["count"] == 0
            report = c.post("/v1/consolidate", json={"observe": True}).json()
            oid, = report["observe"]["formed"]
            o, = c.get("/v1/observations").json()["observations"]
            assert (o["statement"], o["count"]) == (DARK, 2)
            ask = lambda **b: c.post("/v1/recall", json={"query": "dark roast", **b})
            assert "observation" not in ask().text
            assert ask(include_observations=True).json()["results"][0]["observation"]["count"] == 2
            toon = ask(include_observations=True, format="toon").text
            assert "statement" in toon and "uncounted" not in toon
            assert c.post(f"/v1/observations/{oid}/dismiss").json()["dismissed"]
            assert c.get("/v1/observations").json()["count"] == 0
            assert c.post("/v1/observations/nope/dismiss").status_code == 404

    def test_cli(self, m, tmp_path):
        from click.testing import CliRunner
        from revien.cli import main
        m.say(DARK), m.say(DARK)
        db = ["--db", str(tmp_path / "m.db")]
        run = lambda *a: CliRunner().invoke(main, [*a, *db])
        assert "Run 'revien dream --observe'" in run("observations").output
        assert "1 formed" in run("dream", "--observe").output
        out = run("observations").output
        assert DARK in out and "said in 2 conversations" in out
        import json
        ask = ("recall", "dark roast")
        assert "Said in 2 conversations" in run(*ask, "--observations").output
        assert "Said in" not in run(*ask).output
        js = run(*ask, "--observations", "--json-output").output
        assert json.loads(js[js.index("{"):])["results"][0]["observation"]["count"] == 2
        assert "observation" not in run(*ask, "--json-output").output
        toon = run(*ask, "--observations", "--format", "toon").output
        assert "observation" in toon and "uncounted" not in toon
        oid = m.store.list_observations()[0]["observation_id"]
        assert "untouched" in run("observations", "--dismiss", oid).output
        assert run("observations", "--dismiss", "nope").exit_code == 1

    def test_mcp_gives_the_words_and_no_count(self, m):
        pytest.importorskip("mcp")
        import asyncio, json
        from revien.mcp_server import build_mcp_server
        m.say(DARK), m.say(DARK)
        m.observe()
        server = build_mcp_server(engine=RetrievalEngine(m.store), pipeline=m.pipeline)
        res = asyncio.run(server.call_tool("revien_recall", {
            "query": "dark roast", "include_observations": True}))
        content = res[0] if isinstance(res, tuple) else res
        o = json.loads(content[0].text)["results"][0]["observation"]
        assert o["statement"] == DARK and "count" not in o


# ── what a forget brings back ─────────────────────────────────────────────

class TestForgettingACorrection:
    CHANGE = "I no longer drink dark roast."

    @pytest.fixture
    def changed(self, m):
        for _ in range(4):
            m.say(DARK)
        m.say("I love smoky dark roast.")
        m.say(self.CHANGE)
        m.observe()
        m.change = m.claims("no longer")[0].node_id
        return m

    def test_the_preview_says_what_would_lead_again(self, changed):
        plan = changed.ops._forget_engine().forget(changed.change, dry_run=True)
        assert [(r["statement"], r["conversations"]) for r in plan["would_lead_again"]] \
            == [(DARK, 4), ("I love smoky dark roast.", 1)]

    def test_the_forget_goes_through_and_says_it_too(self, changed):
        done = changed.ops.forget_node(changed.change)
        assert done["status"] == "forgotten"
        assert done["leads_again"][0]["statement"] == DARK
        assert changed.one.statement.text == DARK
        dump = "\n".join(changed.store._get_conn().iterdump())
        assert "no longer drink" not in dump

    def test_the_older_ones_go_with_it_when_asked(self, changed):
        done = changed.ops.forget_node(changed.change, with_older=True)
        assert done["status"] == "forgotten" and len(done["older_forgotten"]) == 2
        assert "leads_again" not in done and changed.seen() == []
        assert "dark roast" not in "\n".join(changed.store._get_conn().iterdump())

    def test_no_word_of_it_for_anything_else(self, changed):
        ops = changed.ops
        changed.say("I hate green tea."), changed.say("I love green tea.")
        for node in changed.claims("green tea") + changed.claims("love dark"):
            assert "would_lead_again" not in ops._forget_engine().forget(
                node.node_id, dry_run=True)
        assert "leads_again" not in ops.forget_node(changed.claims("love dark")[0].node_id)

    def test_one_claim_that_holds_both_takes_both_along(self, m):
        """Dedup can file a change under the claim it changes."""
        m.say(DARK)
        claim, = m.claims()
        ctx = m.say("Hello, how are things?")
        text = m.store.get_node(ctx).content + "\n" + self.CHANGE
        m.store.update_node(ctx, content=text)
        m.store.record_said(claim.node_id, ctx, [
            (text.index(self.CHANGE), len(text), USER)])
        m.store.record_provenance(
            claim.node_id, m.store.get_provenance(ctx)[0]["unit_id"])
        assert Observer(m.store).read("x", [claim.node_id]).statement.text == self.CHANGE
        assert "would_lead_again" not in m.ops._forget_engine().forget(
            claim.node_id, dry_run=True)

    def test_what_a_second_correction_still_says_does_not_lead(self, changed):
        changed.say("I stopped drinking dark roast.")
        assert "would_lead_again" not in changed.ops._forget_engine().forget(
            changed.change, dry_run=True)

    def test_cli_warns_first_and_offers(self, changed, tmp_path):
        from click.testing import CliRunner
        from revien.cli import main
        run = lambda *a, **k: CliRunner().invoke(
            main, ["forget", changed.change, "--db", str(tmp_path / "m.db"), *a], **k)
        out = run("--preview").output
        assert "would lead again" in out and "said in 4 conversations" in out
        out = run(input="n\nn\n").output
        assert out.index("would lead again") < out.index("Forget those too?") \
            < out.index("Forget this?") and "Nothing was changed" in out
        assert changed.claims("no longer")
        assert "forgot 2 older claim" in run(input="y\ny\n").output
        assert not changed.claims("dark roast")

    def test_rest(self, changed, tmp_path):
        from fastapi.testclient import TestClient
        from revien.daemon.server import create_app
        with TestClient(create_app(db_path=str(tmp_path / "m.db"))) as c:
            url = f"/v1/nodes/{changed.change}/forget"
            assert c.get(url + "/preview").json()["would_lead_again"]
            assert c.post(url, json={"with_older": True}).json()["older_forgotten"]


# ── clean-up ──────────────────────────────────────────────────────────────

class TestRetention:
    def sweep(self, m, mode="archive"):
        m.store._get_conn().execute(
            "UPDATE nodes SET last_referenced = NULL, created_at = '2020-01-01T00:00:00+00:00'")
        return m.ops.apply_retention(mode=mode, days=30)

    def full(self, m):
        for _ in range(8):
            m.say(DARK)
        m.say("I hate dark roast."), m.say("I hate dark roast.")
        m.say("I prefer tabs over spaces.")

    @pytest.mark.parametrize("mode", ["archive", "expire"])
    def test_it_keeps_what_an_observation_stands_on_and_no_more(self, m, mode):
        self.full(m), m.observe()
        assert m.one.count == 8
        done = self.sweep(m, mode)
        o = m.one
        assert (o.statement.text, o.count, o.contested) == (DARK, 2, True)
        left = [n for n in m.store.list_nodes(limit=999) if n.invalidated_at is None]
        contexts = [n for n in left if n.node_type is NodeType.CONTEXT]
        assert len(contexts) == 3  # two that support it, one against
        assert not any("tabs" in n.content for n in left)
        assert done["kept_for_observations"] == 5

    def test_a_correction_stays_with_enough_of_what_it_corrected(self, m):
        for _ in range(8):
            m.say(DARK)
        m.say("I no longer drink dark roast.")
        m.observe(), self.sweep(m)
        assert m.one.statement.text == "I no longer drink dark roast."

    def test_without_observations_the_sweep_is_as_it_was(self, m):
        self.full(m)
        done = self.sweep(m)
        assert "kept_for_observations" not in done
        assert not [n for n in m.store.list_nodes(limit=999) if n.invalidated_at is None]

    def test_a_forget_and_a_delete_go_first(self, m):
        self.full(m), m.observe(), self.sweep(m)
        m.ops.forget_node(m.one.statement.claim_id)
        assert not m.claims("love dark roast")
        m.ops.delete_node(m.claims("hate")[0].node_id)
        assert not m.claims("hate")
