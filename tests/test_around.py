"""The conversation around what recall found (docs/AROUND.md)."""

from datetime import timedelta

import pytest

from revien.ingestion.pipeline import IngestionInput
from revien.ingestion.spoken import ASSISTANT, USER, compose, said_by
from revien.recall_policy import FACTS_ONLY, OwnerOnly, set_policy
from revien.retrieval import around as around_module
from revien.retrieval.engine import RetrievalEngine
from revien.validation import ValidationError, validate_recall
from tests.test_observations import DAY0, Memory

LOVES = "I love dark roast."


class Talk(Memory):
    def __init__(self, path):
        super().__init__(path)
        self.engine = RetrievalEngine(self.store)
        self.engine.touch_on_recall = False

    def session(self, *lines, key="s1", **kw):
        """One conversation kept as one text."""
        text = compose((f"{who.capitalize()}: ", x, who) for who, x in lines)
        return self.pipeline.ingest(IngestionInput(
            source_id=key, content=text, ingest_key=key, session_key=key,
            timestamp=DAY0, **kw)).context_node_id

    def turn(self, n, text, key="chat", runtime="ollama", who=USER, **kw):
        """One message of a chat captured message by message."""
        return self.pipeline.ingest(IngestionInput(
            source_id=f"{key}-{n}", content=said_by(who, text), session_key=key,
            origin_runtime=runtime, timestamp=DAY0 + timedelta(minutes=n),
            **kw)).context_node_id

    def ask(self, lines=25, query="dark roast", **kw):
        kw.setdefault("top_n", 20)
        return self.engine.recall(query, now=DAY0, around=lines, **kw)

    def text(self, lines=25, **kw):
        return "\n--\n".join(p.text for p in self.ask(lines, **kw).passages)


@pytest.fixture
def m(tmp_path):
    mem = Talk(tmp_path / "a.db")
    yield mem
    mem.store.close()


def filler(n, word="Weather"):
    return [(USER, f"{word} chatter number {i}") for i in range(n)]


class TestOffByDefault:
    def test_nothing_extra_is_read_or_returned(self, m, monkeypatch):
        m.session((USER, LOVES), (ASSISTANT, "Noted"))
        monkeypatch.setattr(around_module, "Surroundings", None)
        assert m.engine.recall("dark roast", now=DAY0).passages is None

    def test_the_results_are_the_same_with_it(self, m):
        m.session(*filler(4), (USER, LOVES), *filler(4, "Garden"))
        a, b = (m.engine.recall("dark roast", now=DAY0, around=n).results for n in (0, 25))
        assert a == b and a


class TestOneStoredConversation:
    def test_lines_either_side_in_order(self, m):
        m.session((ASSISTANT, "Which coffee should I order?"), (USER, LOVES),
                  (ASSISTANT, "The two pound bag?"), (USER, "Yes, that one"))
        assert m.text() == ("Assistant: Which coffee should I order?\nUser: I love dark roast.\n"
                            "Assistant: The two pound bag?\nUser: Yes, that one")

    def test_it_reaches_six_lines_and_no_further(self, m):
        m.session(*filler(10, "Before"), (USER, LOVES), *filler(10, "After"))
        lines = m.text().split("\n")
        assert lines[0].endswith("number 4") and lines[-1].endswith("number 5")
        assert len(lines) == 13

    def test_the_nearest_lines_win_when_there_is_little_room(self, m):
        m.session(*filler(5, "Before"), (USER, LOVES), *filler(5, "After"))
        assert m.text(3) == ("User: Before chatter number 4\nUser: I love dark roast.\n"
                             "User: After chatter number 0")

    @pytest.mark.parametrize("room", [1, 2, 7, 13])
    def test_never_more_lines_than_asked_for(self, m, room):
        m.session(*filler(9), (USER, LOVES), *filler(9))
        assert sum(len(p.text.split("\n")) for p in m.ask(room).passages) == room

    def test_two_finds_close_together_share_a_passage(self, m):
        m.session((USER, LOVES), (USER, "Nice day"), (USER, "I hate dark roast ice cream."))
        found = m.ask().passages
        assert len(found) == 1 and len(found[0].around) >= 2

    def test_a_text_with_no_known_speakers(self, m):
        m.pipeline.ingest(IngestionInput(
            source_id="plain", content="Which coffee?\nI love dark roast.\nThe big bag",
            timestamp=DAY0))
        assert m.text() == "Which coffee?\nI love dark roast.\nThe big bag"

    def test_a_claim_nobody_can_place_brings_nothing(self, m):
        from revien.graph.schema import Node, NodeType
        node = m.store.add_node(Node(node_type=NodeType.FACT, label="x", content="Reworded"))
        assert around_module.Surroundings(m.store).passages([node.node_id], 25) == []

    def test_a_very_long_line_is_cut_around_the_find(self, m):
        m.session((USER, "word " * 400 + ". " + LOVES + " " + "more " * 400))
        text = m.text()
        assert LOVES in text and len(text) < around_module.LINE_CHARS + 10
        assert text.startswith("...") and text.endswith("...")


class TestMessageByMessage:
    def test_the_messages_before_and_after(self, m):
        m.turn(1, "Which coffee?", who=ASSISTANT)
        m.turn(2, LOVES)
        m.turn(3, "The big bag?", who=ASSISTANT)
        assert m.text() == "Which coffee?\nI love dark roast.\nThe big bag?"

    def test_another_chat_stays_out(self, m):
        m.turn(1, "Secret of another chat", key="other")
        m.turn(2, LOVES)
        assert m.text() == LOVES

    def test_the_same_key_in_another_program_is_another_chat(self, m):
        m.turn(1, "Said to someone else", runtime="hermes")
        m.turn(2, LOVES)
        assert "someone else" not in m.text()

    def test_no_session_no_neighbours(self, m):
        m.turn(1, "Which coffee?", key=None)
        m.turn(2, LOVES, key=None)
        assert m.text() == LOVES

    def test_a_recalled_message_brings_its_neighbours(self, m):
        first = m.turn(1, "The kiln is broken again")
        m.turn(2, "Try the blue fuse")
        (found,) = around_module.Surroundings(m.store).passages([first], 25)
        assert found.text == "The kiln is broken again\nTry the blue fuse"

    def test_a_recalled_message_of_several_lines_brings_them_too(self, m):
        """Its own lines are whole in the results, so they are not said twice,
        and what came before and after is not joined up as if they were."""
        m.turn(1, "What went wrong?", who=ASSISTANT)
        mid = m.turn(2, "The kiln is broken\n\nit smells of smoke\nand hums")
        m.turn(3, "Try the blue fuse", who=ASSISTANT)
        found = around_module.Surroundings(m.store).passages([mid], 25)
        assert [p.text for p in found] == ["What went wrong?", "Try the blue fuse"]
        assert all(p.around == [mid] for p in found)

    def test_nothing_else_repeats_a_recalled_message(self, m):
        """Not a claim taken from it, and not a find in the message before."""
        first = m.turn(1, "What went wrong?", who=ASSISTANT)
        mid = m.turn(2, "It is all fine\n" + LOVES + "\nand it hums")
        m.turn(3, "Try the blue fuse", who=ASSISTANT)
        results = m.engine.recall("dark roast", now=DAY0, around=25, include_context=True)
        ids = [r.node_id for r in results.results]
        assert mid in ids and len(ids) > 1
        for asked in (ids, [first, mid], [mid, first]):
            text = [p.text for p in around_module.Surroundings(m.store).passages(asked, 25)]
            assert sorted(text) == ["Try the blue fuse", "What went wrong?"]

    def test_a_message_of_several_lines_with_nothing_beside_it(self, m):
        only = m.turn(1, "one\ntwo")
        assert around_module.Surroundings(m.store).passages([only], 25) == []


KILN = "the blue fuse for the kiln is behind the paint tins"


class TestLinesFoundByTheirWords:
    """Lines no claim was ever taken from."""

    def test_such_a_line_is_found_with_its_neighbours(self, m):
        m.session((USER, "where did we put that thing"), (ASSISTANT, KILN), (USER, "ah right"))
        (found,) = m.ask(query="kiln fuse").passages
        assert found.text == ("User: where did we put that thing\nAssistant: " + KILN
                              + "\nUser: ah right")

    def test_in_a_chat_captured_message_by_message(self, m):
        m.turn(1, "where did we put that thing")
        m.turn(2, KILN, who=ASSISTANT)
        assert KILN in m.text(query="kiln fuse")

    def test_other_endings_of_a_word(self, m):
        m.session((USER, "nana moved to the coast"), *filler(3))
        assert "nana moved" in m.text(query="who is moving")

    def test_only_whole_words(self, m):
        m.session((USER, "her career took off"), *filler(3))
        assert "career" not in m.text(query="car")

    def test_the_rare_word_counts_for_more(self, m):
        m.session(*[(USER, f"garden garden notes {i}") for i in range(30)],
                  (USER, "garden heliotrope"))
        assert "heliotrope" in m.text(1, query="garden heliotrope")

    @pytest.mark.parametrize("query", ["what is it", "???", "c++ (.*[", "\\"])
    def test_a_question_without_usable_words(self, m, query):
        m.session((USER, "nothing to see"), *filler(3))
        assert "nothing to see" not in m.text(query=query)

    def test_a_recalled_message_is_not_handed_over_alone_again(self, m):
        a = m.turn(1, "kiln one", key="a")
        m.turn(1, "kiln two", key="b")
        s = around_module.Surroundings(m.store)
        both = [p.text for p in s.passages([a], 25, "kiln")]
        assert sorted(both) == ["kiln one", "kiln two"]
        assert len([p for p in s.passages([a], 2, "kiln") if p.text == "kiln one"]) <= 1

    @pytest.mark.parametrize("room", [1, 2, 3, 25])
    def test_a_recalled_message_of_several_lines_is_not_searched_again(self, m, room):
        """It is whole in the results. Its words must not bring it back line by
        line, nor use up the room of finds elsewhere."""
        m.turn(1, "What went wrong?", who=ASSISTANT)
        mid = m.turn(2, "\n".join([LOVES, *(f"kiln note {i}" for i in range(30))]))
        m.turn(3, "Try the blue fuse", who=ASSISTANT)
        m.turn(1, "an older kiln", key="b")
        claim = next(r.node_id for r in m.ask().results)
        s = around_module.Surroundings(m.store)
        text = [p.text for p in s.passages([mid, claim], room, "kiln dark roast")]
        assert text[0] == "an older kiln"
        assert set(text) <= {"an older kiln", "What went wrong?", "Try the blue fuse"}
        assert len(text) == min(room, 3)

    def test_half_the_room_is_for_more_finds(self, m):
        for i in range(12):
            m.session(*filler(8), (USER, f"kiln number {i}"), *filler(8), key=f"k{i}")
        assert m.text(12, query="kiln").count("kiln number") >= 6

    def test_with_little_time_the_rarer_word_leads(self, m, monkeypatch):
        m.session(*[(USER, f"garden notes {i}") for i in range(30)], (USER, "a heliotrope garden"),
                  (USER, "one more heliotrope"))
        whole = m.text(1, query="garden heliotrope")
        monkeypatch.setattr(around_module, "CLOSE_LOOKS", 3)
        assert m.text(1, query="garden heliotrope") == whole == "User: a heliotrope garden"
        assert "garden" in m.text(1, query="garden")

    def test_a_word_that_is_everywhere_is_looked_for_in_the_newest(self, m, monkeypatch):
        for i in range(6):
            m.session(*[(USER, f"garden notes {i} {j}") for j in range(4)], key=f"g{i}")
        monkeypatch.setattr(around_module, "CLOSE_LOOKS", 5)
        text = m.text(4, query="garden")
        assert "garden notes 5" in text and "garden notes 0" not in text

    def test_letters_that_grow_when_lowered_move_nothing(self, m):
        m.session((USER, "\u0130" * 40), (USER, KILN), (USER, "tail"))
        assert KILN in m.text(1, query="kiln")

    def test_what_may_not_be_shown_is_not_found(self, m):
        from revien.graph.archive import ConversationArchive
        gone = m.turn(1, KILN, key="gone")
        m.turn(600, "kiln news of later", key="late")
        m.turn(2, "kiln of another program", key="else", runtime="hermes")
        ConversationArchive(m.store, m.ops).archive(gone)
        assert "paint tins" not in m.text(query="kiln")
        assert "later" not in m.text(query="kiln", as_of=DAY0 + timedelta(minutes=5))
        assert "another program" not in m.text(query="kiln", source="ollama")

    def test_forgotten_words_cannot_be_searched(self, m):
        node = m.turn(1, KILN)
        assert KILN in m.text(query="kiln")
        m.store.update_node(node, content="nothing here now")
        assert m.text(query="kiln") == ""


class TestWhatStaysOut:
    def test_no_line_is_dropped_for_how_it_sounds(self, m):
        m.session((USER, LOVES), (USER, "You can always count on me for support!"),
                  (USER, "We got this!"))
        assert "count on me" in m.text() and "[...]" not in m.text()

    def test_an_archived_neighbour(self, m):
        from revien.graph.archive import ConversationArchive
        gone = m.turn(1, "Something put away")
        m.turn(2, LOVES)
        ConversationArchive(m.store, m.ops).archive(gone)
        assert "put away" not in m.text()

    def test_a_neighbour_from_a_filtered_source(self, m):
        m.session((USER, LOVES), (USER, "Only here"), origin_runtime="codex")
        assert "Only here" in m.text(source="codex")
        assert m.ask(source="hermes").passages == []

    def test_what_was_said_after_the_moment_asked_about(self, m):
        m.turn(1, LOVES)
        m.turn(600, "Said much later")
        assert "much later" in m.text()
        assert "much later" not in m.text(as_of=DAY0 + timedelta(minutes=5))

    def test_facts_only_needs_the_owner(self, m):
        m.session((USER, LOVES), (USER, "Nice day"))
        token = set_policy(m.store, FACTS_ONLY)
        with pytest.raises(OwnerOnly):
            m.ask()
        assert m.ask(owner_token=token).passages

    def test_forgotten_words_are_gone_from_it(self, m):
        m.session((USER, LOVES), (USER, "The code word is heron"))
        assert "heron" in m.text()
        node = next(n for n in m.store.list_nodes(limit=99) if "heron" in n.content
                    and n.node_type.value == "context")
        m.store.update_node(node.node_id, content=node.content.replace("heron", ""))
        assert "heron" not in m.text()


class TestFaces:
    @pytest.mark.parametrize("bad", [-1, 101, True, "5"])
    def test_bounds(self, bad):
        with pytest.raises(ValidationError):
            validate_recall("x", 5, around=bad)

    def test_rest(self, m):
        from fastapi.testclient import TestClient
        from revien.daemon.server import create_app
        path = m.store.db_path
        m.session((USER, LOVES), (USER, "Nice day"))
        with TestClient(create_app(db_path=str(path)), client=("127.0.0.1", 5)) as c:
            ask = lambda **kw: c.post("/v1/recall", json={"query": "dark roast", **kw})
            assert "passages" not in ask().json()
            assert "Nice day" in ask(around=10).json()["passages"][0]["text"]
            assert ask(around=500).status_code == 400
            assert "Nice day" in ask(around=10, format="toon").text

    def test_cli(self, m):
        from click.testing import CliRunner
        from revien.cli import main
        m.session((USER, LOVES), (USER, "Nice day"))
        run = lambda *a: CliRunner().invoke(
            main, ["recall", "dark roast", "--db", str(m.store.db_path), *a]).output
        assert "Nice day" not in run()
        assert "Nice day" in run("--around", "10")
        assert "Nice day" in run("--around", "10", "--json-output")

    def test_cli_shows_lines_no_result_stands_beside(self, m):
        from click.testing import CliRunner
        from revien.cli import main
        m.session((USER, "where did we put the kiln fuse"), (ASSISTANT, "behind the tins"))
        run = lambda q, *a: CliRunner().invoke(
            main, ["recall", q, "--db", str(m.store.db_path), *a]).output
        nothing = "No memories found for that query.\n"
        assert m.ask(query="kiln fuse").results == []
        shown = run("kiln fuse", "--around", "10")
        assert "where did we put the kiln fuse" in shown and "behind the tins" in shown
        assert nothing not in shown
        assert "Found 0" not in shown and "Said around it" not in shown
        assert "No memories found, but these lines match" in shown
        assert run("kiln fuse") == nothing
        assert run("zeppelin", "--around", "10") == nothing

    def test_cli_says_which_lines_stand_beside_a_result(self, m):
        from click.testing import CliRunner
        from revien.cli import main
        m.session((USER, LOVES), (USER, "Nice day"))
        m.session((USER, "a dark kiln"), key="s2")
        shown = CliRunner().invoke(main, [
            "recall", "dark roast", "--db", str(m.store.db_path), "--around", "10"]).output
        beside, matching = shown.index("Said around it ("), shown.index("Matching lines (")
        assert shown.index("Nice day") > beside and shown.index("a dark kiln") > matching
