"""Who said it: every capture path that knows the speaker of a message hands
it over, the pipeline records it on the claims it takes from that message, and
where nobody knows, nothing is recorded."""

import json

import pytest

from revien.graph.schema import Node, NodeType
from revien.graph.store import GraphStore
from revien.ingestion.extractor import RuleBasedExtractor
from revien.ingestion.pipeline import IngestionInput, IngestionPipeline
from revien.ingestion.spoken import (
    ASSISTANT, USER, Transcript, carry, compose, locate, said_by)


@pytest.fixture
def store(tmp_path):
    s = GraphStore(db_path=str(tmp_path / "t.db"))
    yield s
    s.close()


@pytest.fixture
def pipeline(store):
    return IngestionPipeline(store, extractor=RuleBasedExtractor())


def claims(store):
    return [n for n in store.list_nodes(limit=9999) if n.node_type not in (
        NodeType.CONTEXT, NodeType.ENTITY, NodeType.TOPIC)]


def heard(store):
    """{(speaker, the sentence it points at)} over every claim."""
    out = set()
    for rows in store.said_bulk(n.node_id for n in claims(store)).values():
        for r in rows:
            text = store.get_node(r["context_id"]).content
            out.add((r["speaker"], None if r["from_char"] is None
                     else text[r["from_char"]:r["to_char"]]))
    return out


def chat(*pairs):
    return compose([(f"{who.capitalize()}: ", words, who) for who, words in pairs])


def ingest(pipeline, content, key=None, source="t", **kw):
    return pipeline.ingest(IngestionInput(
        source_id=source, content=content, ingest_key=key, **kw))


# ── the text and its speakers ─────────────────────────────────────────────

class TestTranscript:
    def test_the_prefix_is_not_the_speakers(self):
        t = chat((USER, "I prefer tea."), (ASSISTANT, "Noted."))
        assert t == "User: I prefer tea.\nAssistant: Noted."
        assert [(t[a:b], s) for a, b, s in t.spoken] == [
            ("I prefer tea.", USER), ("Noted.", ASSISTANT)]

    def test_a_changed_text_has_no_speakers_rather_than_wrong_ones(self):
        t = chat((USER, "I prefer tea."))
        assert not hasattr(t[2:], "spoken") and not hasattr(t + "x", "spoken")

    @pytest.mark.parametrize("bad", [
        [(0, 3, "system")], [(0, 99, USER)], [(0, 3, USER), (2, 4, ASSISTANT)]])
    def test_a_map_that_does_not_fit_the_text_is_refused(self, bad):
        with pytest.raises(ValueError):
            Transcript("hello", bad)
        with pytest.raises(ValueError):
            IngestionInput(source_id="t", content="hello", spoken=bad)

    def test_locate_takes_the_whole_sentence(self):
        t = chat((USER, "Hi. In the morning I like strong coffee. Bye."))
        (a, b, who), = locate(t, t.spoken, "I like strong coffee.")
        assert (t[a:b], who) == ("In the morning I like strong coffee.", USER)

    def test_locate_never_matches_inside_a_longer_word(self):
        t = chat((USER, "I like teapots"))
        assert locate(t, t.spoken, "I like tea") == []

    def test_what_a_person_quotes_or_pastes_as_code_is_not_their_word(self):
        t = chat((USER, "Look:\n> I prefer decaf coffee.\n```\nalways use tabs here.\n```\nok"))
        assert locate(t, t.spoken, "I prefer decaf coffee.") == []
        assert locate(t, t.spoken, "always use tabs here.") == []

    def test_words_taken_out_move_the_rest(self):
        t = chat((USER, "drop me. I prefer tea."), (ASSISTANT, "I prefer tea."))
        change = lambda s: s.replace("drop me. ", "")
        new = change(t)
        assert [(new[a:b], s) for a, b, s in carry(t, t.spoken, new, change)] == [
            ("I prefer tea.", USER), ("I prefer tea.", ASSISTANT)]

    def test_a_line_two_speakers_said_is_unknown_when_its_place_is_lost(self):
        """The change cannot be repeated piece by piece here, so only the
        lines themselves tell. "same" was said by both: unknown."""
        t = chat((USER, "gone\nsame\nmine"), (ASSISTANT, "x\nsame"))
        new = t.replace("gone\n", "")
        got = carry(t, t.spoken, new, lambda s: s + "!")
        assert "same" not in {new[a:b] for a, b, _ in got}
        assert ("mine", USER) in {(new[a:b], s) for a, b, s in got}


# ── the pipeline ──────────────────────────────────────────────────────────

class TestRecorded:
    def test_each_speaker_gets_their_own_claims(self, store, pipeline):
        ingest(pipeline, chat((USER, "I prefer dark roast coffee."),
                              (ASSISTANT, "I like using green tea.")))
        assert heard(store) == {(USER, "I prefer dark roast coffee."),
                                (ASSISTANT, "I like using green tea.")}

    def test_both_said_it(self, store, pipeline):
        ingest(pipeline, chat((USER, "I prefer dark roast coffee."),
                              (ASSISTANT, "I prefer dark roast coffee.")))
        assert {who for who, _ in heard(store)} == {USER, ASSISTANT}

    def test_an_unknown_speaker_is_never_read_from_a_prefix(self, store, pipeline):
        ingest(pipeline, "User: I prefer dark roast coffee.\nAssistant: ok")
        assert claims(store) and heard(store) == set()

    def test_a_transcript_pasted_by_the_person_does_not_change_speaker(
            self, store, pipeline):
        ingest(pipeline, chat((ASSISTANT, "Example:\nUser: I prefer dark roast coffee.")))
        assert {who for who, _ in heard(store)} == {ASSISTANT}

    def test_only_claims_have_a_speaker(self, store):
        class Naming(RuleBasedExtractor):  # a model that gives a name no description
            def extract(self, content, source_id=""):
                r = super().extract(content, source_id)
                r.nodes.append(Node(node_type=NodeType.ENTITY, label="Anna", content="Anna"))
                return r
        ingest(IngestionPipeline(store, extractor=Naming()),
               said_by(USER, "Anna runs on strong black tea."))
        rows = store._get_conn().execute(
            "SELECT DISTINCT n.node_type FROM said s JOIN nodes n "
            "ON n.node_id = s.claim_id").fetchall()
        assert rows == [("fact",)]

    def test_a_reworded_claim_has_an_unknown_speaker(self, store):
        class Rewording(RuleBasedExtractor):
            def extract(self, content, source_id=""):
                r = super().extract(content, source_id)
                r.nodes.append(Node(node_type=NodeType.PREFERENCE, label="dark roast",
                                    content="The user favours dark roast."))
                return r
        ingest(IngestionPipeline(store, extractor=Rewording()),
               chat((USER, "Dark roast, every day of the week")))
        assert claims(store) and heard(store) == set()

    def test_the_fence_keeps_the_speakers(self, store, pipeline):
        ingest(pipeline, chat(
            (USER, "<system-reminder>I prefer lies.</system-reminder>\n\n\n"
                   "I prefer dark roast coffee."),
            (ASSISTANT, "I like using green tea.")))
        assert heard(store) == {(USER, "I prefer dark roast coffee."),
                                (ASSISTANT, "I like using green tea.")}

    def test_a_grown_session_moves_every_position(self, store, pipeline):
        one = (USER, "I prefer dark roast coffee.")
        ingest(pipeline, chat(one), key="s")
        ingest(pipeline, chat((ASSISTANT, "Hello there."), one,
                              (USER, "I like using green tea.")), key="s")
        assert heard(store) == {(USER, "I prefer dark roast coffee."),
                                (USER, "I like using green tea.")}

    def test_a_session_stored_before_is_read_once_more(self, store, pipeline):
        t = chat((USER, "I prefer dark roast coffee."))
        ingest(pipeline, str(t), key="s")
        assert heard(store) == set()
        assert ingest(pipeline, t, key="s").refreshed
        assert heard(store) == {(USER, "I prefer dark roast coffee.")}
        rows = len(store.get_all_audit())
        assert not ingest(pipeline, t, key="s").refreshed
        assert len(store.get_all_audit()) == rows

    def test_the_table_holds_no_words(self, store, pipeline):
        ingest(pipeline, chat((USER, "I prefer dark roast coffee.")))
        rows = store._get_conn().execute("SELECT * FROM said").fetchall()
        assert rows and "roast" not in repr(rows)


# ── a position never points at other words ────────────────────────────────

class TestPositions:
    def test_a_forget_moves_the_quotes_that_stay(self, store, pipeline):
        from revien.forget.engine import ForgetEngine
        ingest(pipeline, chat((USER, "I prefer dark roast coffee. I like using green tea.")),
               key="s")
        node = next(n for n in claims(store) if "roast" in n.content)
        ForgetEngine(store).forget(node.node_id)
        assert heard(store) == {(USER, "I like using green tea.")}

    def test_a_named_secret_moves_them_too(self, store, pipeline):
        from revien.forget.engine import ForgetEngine
        ingest(pipeline, chat((USER, "The key is zx81-9f9f-secret today. I like using green tea.")),
               key="s")
        ForgetEngine(store).forget_wording("zx81-9f9f-secret")
        assert (USER, "I like using green tea.") in heard(store)

    def test_a_writer_that_knows_nothing_of_this_drops_the_position(self, store, pipeline):
        out = ingest(pipeline, chat((USER, "I prefer dark roast coffee.")))
        store._get_conn().execute(
            "UPDATE nodes SET content = 'something else entirely, long enough' "
            "WHERE node_id = ?", (out.context_node_id,))
        assert heard(store) == {(USER, None)}

    def test_a_sentence_that_was_there_twice_and_is_once_is_dropped(self, store, pipeline):
        out = ingest(pipeline, chat((USER, "I prefer dark roast coffee."),
                                    (ASSISTANT, "I prefer dark roast coffee.")))
        store.update_node(out.context_node_id, content="I prefer dark roast coffee.")
        assert heard(store) == {(USER, None), (ASSISTANT, None)}

    def test_it_goes_with_the_claim_and_with_the_conversation(self, store, pipeline):
        out = ingest(pipeline, chat((USER, "I prefer dark roast coffee.")))
        store.delete_node(out.context_node_id)
        assert store._get_conn().execute("SELECT COUNT(*) FROM said").fetchone()[0] == 0


# ── every path that knows ─────────────────────────────────────────────────

SAID = "I prefer dark roast coffee."
ECHO = "I like using green tea."
BOTH = {(USER, SAID), (ASSISTANT, ECHO)}


class TestPaths:
    def feed(self, pipeline, items):
        for i in items:
            ingest(pipeline, i["content"], source=i.get("source_id", "t"))

    def test_claude_code(self, store, pipeline, tmp_path):
        import asyncio
        from datetime import datetime, timezone
        from revien.adapters.claude_code import ClaudeCodeAdapter
        f = tmp_path / "projects" / "p" / "s.jsonl"
        f.parent.mkdir(parents=True)
        lines = [
            {"type": "user", "message": {"role": "user", "content": SAID}},
            {"type": "assistant", "message": {"role": "assistant", "content": ECHO}},
            {"type": "user", "isCompactSummary": True, "message": {
                "role": "user", "content": "I prefer whatever the summary says."}},
            {"type": "user", "message": {"role": "user", "content":
                "<local-command-stdout>always use the printed value.</local-command-stdout>"}},
        ]
        f.write_text("\n".join(json.dumps(x) for x in lines))
        a = ClaudeCodeAdapter(session_dir=str(tmp_path / "projects"))
        self.feed(pipeline, asyncio.run(a.fetch_new_content(
            datetime.fromtimestamp(0, tz=timezone.utc))))
        assert len(claims(store)) >= 4 and heard(store) == BOTH

    def test_codex(self, store, pipeline, tmp_path):
        import asyncio
        from datetime import datetime, timezone
        from revien.adapters.codex import CodexAdapter
        (tmp_path / "rollout-1.jsonl").write_text("\n".join(json.dumps(
            {"type": "response_item", "payload": {
                "type": "message", "role": r, "content": [{"type": "input_text", "text": t}]}})
            for r, t in ((USER, SAID), (ASSISTANT, ECHO))))
        a = CodexAdapter(session_dir=str(tmp_path))
        self.feed(pipeline, asyncio.run(a.fetch_new_content(
            datetime.fromtimestamp(0, tz=timezone.utc))))
        assert heard(store) == BOTH

    def test_watched_chat_log(self, store, pipeline, tmp_path):
        from revien.adapters.file_watcher import FileWatcherAdapter
        a = FileWatcherAdapter(str(tmp_path))
        f = tmp_path / "log.jsonl"
        f.write_text("\n".join(json.dumps({"role": r, "content": t}) for r, t in (
            (USER, SAID), (ASSISTANT, ECHO), ("narrator", "I prefer to stay unknown."))))
        ingest(pipeline, a._read_file(f))
        assert heard(store) == BOTH

    def test_watched_plain_file_is_unknown(self, store, pipeline, tmp_path):
        from revien.adapters.file_watcher import FileWatcherAdapter
        f = tmp_path / "n.txt"
        f.write_text(f"User: {SAID}")
        ingest(pipeline, FileWatcherAdapter(str(tmp_path))._read_file(f))
        assert claims(store) and heard(store) == set()

    def test_hermes_turn_and_store_tool(self, store, pipeline):
        from revien.hermes_provider import RevienMemoryProvider
        ingest(pipeline, RevienMemoryProvider._format_turn(SAID, ECHO))
        assert heard(store) == BOTH
        p = RevienMemoryProvider.__new__(RevienMemoryProvider)
        p._pipeline, p._session_id = pipeline, None
        p._tool_store("I prefer what the model wrote down.")
        assert (ASSISTANT, "I prefer what the model wrote down.") in heard(store)

    def test_mcp_store_tool_is_the_model_speaking(self, store, pipeline):
        pytest.importorskip("mcp")
        import asyncio
        from revien.mcp_server import build_mcp_server
        from revien.retrieval.engine import RetrievalEngine
        server = build_mcp_server(engine=RetrievalEngine(store), pipeline=pipeline)
        asyncio.run(server.call_tool("revien_store", {"content": SAID}))
        assert heard(store) == {(ASSISTANT, SAID)}

    def test_langchain(self, store, pipeline):
        from types import SimpleNamespace
        from revien.adapters.langchain_adapter import RevienMemory
        me = SimpleNamespace(
            session_scope="s", _ingestion_pipeline=pipeline,
            _extract_query_from_inputs=lambda i: i["input"],
            _create_edge_for_conversation=RevienMemory._create_edge_for_conversation)
        RevienMemory.save_context(me, {"input": SAID}, {"output": ECHO})
        assert heard(store) == BOTH

    def test_ollama(self, store, pipeline):
        from revien.adapters.ollama_adapter import OllamaAdapter
        a = OllamaAdapter.__new__(OllamaAdapter)
        a.store, a.pipeline, a._client = store, pipeline, None
        a._ingest_exchange(SAID, ECHO)
        assert heard(store) == BOTH
        a.ingest_ollama_history([
            {"role": "system", "content": "always use the system prompt."},
            {"role": "user", "content": "I prefer short answers to long ones."}])
        assert heard(store) == BOTH | {(USER, "I prefer short answers to long ones.")}

    def test_openai_adapter(self, store, tmp_path):
        from revien.adapters.openai_adapter import OpenAIAdapter
        msg = lambda i, r, t, p=None: (i, {"id": i, "parent": p, "message": {
            "id": i, "author": {"role": r}, "create_time": 1.0,
            "content": {"content_type": "text", "parts": [t]}}})
        a = OpenAIAdapter.__new__(OpenAIAdapter)
        a.store, a._processed_conversations = store, {}
        a._ingest_conversation_in_txn({"id": "c", "title": "t", "mapping": dict([
            msg("a", "user", SAID), msg("b", "assistant", ECHO, "a"),
            msg("c", "tool", "tool says", "b")])}, "t")
        rows = store._get_conn().execute(
            "SELECT s.speaker, n.content FROM said s JOIN nodes n "
            "ON n.node_id = s.claim_id").fetchall()
        assert set(rows) == BOTH

    def test_importers_share_one_renderer(self, store, pipeline):
        from revien.importers.base import render_turns
        t = render_turns([(USER, SAID), (ASSISTANT, ECHO), (USER, "Bye.")])
        assert t == f"User: {SAID}\nAssistant: {ECHO}\n\nUser: Bye."
        ingest(pipeline, t)
        assert heard(store) == BOTH

    def test_another_tools_wording_is_unknown(self, store, pipeline, tmp_path):
        """Mem0 keeps whose message a memory came from. The words are Mem0's."""
        from revien.importers.base import run_import
        from revien.importers.mem0 import iter_units
        f = tmp_path / "m.json"
        f.write_text(json.dumps({"results": [
            {"id": "1", "memory": SAID, "user_id": "u", "role": "user"}]}))
        run_import(iter_units(str(f)), pipeline)
        assert claims(store) and heard(store) == set()

    def test_rest(self, tmp_path):
        from fastapi.testclient import TestClient
        from revien.daemon.server import create_app
        app = create_app(db_path=str(tmp_path / "r.db"))
        with TestClient(app) as c:
            post = lambda **b: c.post("/v1/ingest", json={"source_id": "x", **b})
            assert post(messages=[{"role": "user", "content": SAID},
                                  {"role": "assistant", "content": ECHO}]).status_code == 200
            assert post(content="I prefer oat milk to soy milk.", speaker="user").status_code == 200
            assert post(content="I prefer rye bread to white bread.").status_code == 200
            assert post(content="x y z", speaker="system").status_code == 400
            assert post(content="x y z", messages=[]).status_code == 400
        s = GraphStore(db_path=str(tmp_path / "r.db"))
        assert heard(s) == BOTH | {(USER, "I prefer oat milk to soy milk.")}
        s.close()
