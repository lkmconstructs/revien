"""A claim is a repeat only when it says the same thing of the same thing.

"I don't like dark roast" was filed as one more mention of "I love dark
roast": the label is only the topic, and dedup compared labels. The same path
merged "never use" into "always use", oat milk into soy milk, and Friday into
Monday. What it merged was gone from the claims, and stood only in the stored
conversation.
"""

import pytest

from revien.graph.operations import GraphOperations
from revien.graph.schema import EdgeType, Node, NodeType
from revien.graph.store import GraphStore
from revien.ingestion import stance
from revien.ingestion.dedup import Deduplicator
from revien.ingestion.extractor import RuleBasedExtractor
from revien.ingestion.extractor_llm import LLMExtractor
from revien.ingestion.pipeline import IngestionInput, IngestionPipeline
from revien.retrieval.engine import RetrievalEngine
from tests.test_semantic_dedup import _DedupVectorIndex, _PhraseEmbedder


@pytest.fixture
def store(tmp_path):
    s = GraphStore(db_path=str(tmp_path / "t.db"))
    yield s
    s.close()


@pytest.fixture
def say(store):
    """Say each text in a conversation of its own; the claims kept, by type."""
    pipeline = IngestionPipeline(store, extractor=RuleBasedExtractor())
    said = []

    def _say(*texts, kind=NodeType.PREFERENCE):
        for text in texts:
            said.append(text)
            pipeline.ingest(IngestionInput(source_id=f"s{len(said)}", content=text))
        return sorted(n.content for n in store.list_nodes(node_type=kind, limit=999))
    return _say


# ── opposites stay apart ──────────────────────────────────────────────────

@pytest.mark.parametrize("no", [
    "I don't like dark roast.", "I don\u2019t like dark roast.",
    "I do not like dark roast.", "I didn't like dark roast.",
    "I don't really like dark roast.", "I don't think I like dark roast.",
    "I don't want dark roast."])
@pytest.mark.parametrize("yes", ["I love dark roast.", "I like dark roast."])
def test_a_dislike_is_not_one_more_mention_of_the_like(say, yes, no):
    for kept in (say(yes, no), say(no, yes)):
        assert len(kept) == 2
        assert yes in kept


@pytest.mark.parametrize("yes, no, kind", [
    ("Always use semicolons.", "Never use semicolons.", NodeType.PREFERENCE),
    ("Always use semicolons.", "Avoid semicolons.", NodeType.PREFERENCE),
    ("I enjoy long meetings.", "I don't enjoy long meetings.", NodeType.PREFERENCE),
    ("We use Kubernetes.", "We don't use Kubernetes.", NodeType.FACT),
    ("We are using Redis for caching.", "We stopped using Redis for caching.", NodeType.FACT),
    ("We're going with the blue theme.", "We're not going with the blue theme.", NodeType.DECISION),
    ("We decided to ship on Friday morning.", "We haven't decided to ship on Friday morning.",
     NodeType.DECISION)])
def test_nor_is_any_other_opposite(say, yes, no, kind):
    assert len(say(yes, no, kind=kind)) == 2
    assert len(say(no, yes, kind=kind)) == 2


def test_both_said_in_one_conversation_are_both_kept(say):
    assert say("I love dark roast. I don't like dark roast.") == [
        "I don't like dark roast.", "I love dark roast."]


def test_recall_brings_both_sides(say, store):
    say("I love dark roast.", "I don't like dark roast.")
    found = {r.content for r in RetrievalEngine(store).recall("Do I like dark roast?").results}
    assert found == {"I love dark roast.", "I don't like dark roast."}


# ── what was said is not clipped to its opposite ──────────────────────────

@pytest.mark.parametrize("text, kind, kept", [
    ("I didn't like dark roast.", NodeType.PREFERENCE, "I didn't like dark roast."),
    ("I love black coffee. My sister doesn't enjoy long concerts.", NodeType.PREFERENCE,
     "My sister doesn't enjoy long concerts."),
    ("The team never uses Kubernetes.", NodeType.FACT, "The team never uses Kubernetes."),
    ("We are not going to use Kubernetes.", NodeType.FACT,
     "We are not going to use Kubernetes."),
    ("Everyone here just loves it, but we no longer use Kubernetes.", NodeType.FACT,
     "we no longer use Kubernetes.")])
def test_the_word_that_turns_it_round_is_kept(say, text, kind, kept):
    assert kept in say(text, kind=kind)


@pytest.mark.parametrize("text", [
    "Why not use Postgres for storage?", "We don't just use Postgres for storage.",
    "It never fails. Use Postgres for storage."])
def test_a_word_that_turns_nothing_round_changes_nothing(text):
    facts = [n.content.lower() for n in RuleBasedExtractor().extract(text).nodes
             if n.node_type is NodeType.FACT]
    assert facts and all(f.startswith("use postgres") for f in facts)


def test_a_clause_that_starts_out_of_reach_is_not_cut_inside_a_word():
    text = "x" * 150 + " doesn't like dark roast."
    kept = [n.content for n in RuleBasedExtractor().extract(text).nodes
            if n.node_type is NodeType.PREFERENCE]
    assert kept == ["doesn't like dark roast."]


# ── neighbours stay apart ─────────────────────────────────────────────────

@pytest.mark.parametrize("one, other, kind", [
    ("I prefer oat milk.", "I prefer soy milk.", NodeType.PREFERENCE),
    ("I like oat milk.", "I like goat milk.", NodeType.PREFERENCE),
    ("I love dark roast.", "I love dark toast.", NodeType.PREFERENCE),
    ("I hate dark roast.", "I hate dark toast.", NodeType.PREFERENCE),
    ("I like working from home.", "I like working from home on Fridays.", NodeType.PREFERENCE),
    ("I love \u0442\u0451\u043c\u043d\u044b\u0439 \u043a\u043e\u0444\u0435.",
     "I love \u0437\u0435\u043b\u0451\u043d\u044b\u0439 \u0447\u0430\u0439.", NodeType.PREFERENCE),
    ("We decided to ship on Friday morning.", "We decided to ship on Monday morning.",
     NodeType.DECISION),
    ("I will call the dentist tomorrow.", "I will call the florist tomorrow.", NodeType.ACTION),
    ("The backend uses port 8080.", "The backend uses port 8081.", NodeType.FACT),
    ("The server is down for maintenance.", "The database is down for maintenance.",
     NodeType.FACT),
    ("We use Redis.", "We use Rust.", NodeType.ENTITY),
    ("My sister doesn't like dark roast.", "I don't like dark roast.", NodeType.PREFERENCE),
    ("Maria doesn't like dark roast.", "I don't like dark roast.", NodeType.PREFERENCE)])
def test_another_thing_is_another_claim(say, one, other, kind):
    assert len(say(one, other, kind=kind)) == 2


# ── repeats still merge ───────────────────────────────────────────────────

@pytest.mark.parametrize("one, again, kind", [
    ("I love dark roast.", "I love dark roast!", NodeType.PREFERENCE),
    ("I love dark roast.", "I like dark roast.", NodeType.PREFERENCE),
    ("I love dark roast.", "I love dark roasts.", NodeType.PREFERENCE),
    ("I love dark roast.", "I love the dark roast.", NodeType.PREFERENCE),
    ("I don't like dark roast.", "I do not like dark roast.", NodeType.PREFERENCE),
    ("I don't like dark roast.", "I really don\u2019t like dark roasts.", NodeType.PREFERENCE),
    ("I hate dark roast.", "I hate dark roast.", NodeType.PREFERENCE),
    ("Never use semicolons.", "Avoid semicolons.", NodeType.PREFERENCE),
    ("I love cr\u00e8me br\u00fbl\u00e9e.", "I love creme brulee.", NodeType.PREFERENCE),
    ("Remember to feed the cat.", "Don't forget to feed the cat.", NodeType.ACTION),
    ("We decided to ship on Friday morning.", "We decided to ship on Friday morning.",
     NodeType.DECISION),
    ("We don't use Kubernetes.", "We do not use Kubernetes.", NodeType.FACT)])
def test_saying_it_again_is_still_one_claim(say, one, again, kind):
    assert len(say(one, again, kind=kind)) == 1


def test_a_reread_of_the_same_session_adds_nothing(store):
    pipeline = IngestionPipeline(store, extractor=RuleBasedExtractor())
    text = "I love dark roast.\nI don't like dark roast.\nI prefer oat milk.\nI prefer soy milk."
    for n in range(3):
        text += f"\nTurn {n}."
        pipeline.ingest(IngestionInput(source_id="s", ingest_key="s", content=text))
    assert len(store.list_nodes(node_type=NodeType.PREFERENCE, limit=99)) == 4


# ── a model's labels, and names ───────────────────────────────────────────

def claim(label, content="", kind=NodeType.PREFERENCE):
    return Node(node_type=kind, label=label, content=content or label)


@pytest.mark.parametrize("a, b, same", [
    (("likes dark roast",), ("dislikes dark roast",), False),
    (("dark roast", "The user likes dark roast."),
     ("dark roast", "The user dislikes dark roast."), False),
    (("coffee", "The user drinks it daily."), ("coffee", "The user never touches it."), False),
    # the no can stand after the topic
    (("dark roast", "I like dark roast."),
     ("dark roasts", "Dark roasts are not to my taste."), False),
    (("dark roast", "The user likes dark roast."),
     ("dark roast", "Dark roast is something the user dislikes."), False),
    (("dark roast", "The user likes dark roast."),
     ("dark roast", "Dark roast, which the user hates."), False),
    # one negative is not as good as another when it stands elsewhere
    (("dark roast", "The user hates dark roast."),
     ("dark roasts", "The user likes dark roasts without sugar."), False),
    (("dark roast", "The user hates dark roast."),
     ("dark roast", "Without sugar, the user likes dark roast."), False),
    (("dark roast", "Dark roast is not to my taste."),
     ("dark roast", "The user likes dark roast without sugar."), False),
    (("dark roast", "The user can't live without dark roast."),
     ("dark roast", "The user doesn't hate dark roast."), False),
    (("dark roast", "The user likes dark roast without sugar."),
     ("dark roasts", "I like dark roasts without sugar."), True),
    (("dark roast", "The user doesn't hate dark roast."),
     ("dark roast", "The user does not hate dark roast."), True),
    (("dark roast", "The user used to love dark roast."),
     ("dark roast", "The user hates dark roast."), False),
    (("dark roast", "The user likes dark roast."),
     ("dark roast", "The user detests dark roast."), False),
    (("dark roast", "The user hates dark roast."),
     ("dark roast", "The user can't stand dark roast."), True),
    # ... and what is said no to counts
    (("dark roast", "I don't mind dark roast."), ("dark roasts", "I hate dark roasts."), False),
    (("dark roast", "The user doesn't own dark roast."),
     ("dark roast", "The user doesn't like dark roast."), False),
    (("dark roast", "The user never drinks dark roast."),
     ("dark roast", "The user avoids drinking dark roast."), True),
    (("dark roast", "The user never really liked dark roast."),
     ("dark roast", "The user dislikes dark roast."), True),
    (("dark roast", "The user hates dark roast."),
     ("dark roast", "When not tired, the user likes dark roast."), False),
    (("dark roast", "The user likes dark roast."),
     ("dark roast", "When not tired, the user likes dark roast."), False),
    (("dark roast", "The user hates dark roast."),
     ("dark roast", "In the evening, my sister hates dark roast."), False),
    # another spelling and a no in what follows: not surely a repeat
    (("dark roast", "The user likes dark roast."),
     ("dark roasts", "The user likes dark roasts but can't drink them."), False),
    # what follows the claim is detail
    (("dark roast", "The user likes dark roast in the morning."),
     ("dark roast", "The user likes dark roast."), True),
    (("lives in Oslo", "The user lives in Oslo but doesn't own a coat."),
     ("lives in Oslo", "The user lives in Oslo."), True),
    (("lives in Oslo", "The user lives in Oslo, and does not mind the winters."),
     ("lives in Oslo", "The user lives in Oslo."), True),
    (("dark roast", "Not a morning person. Likes dark roast."),
     ("dark roast", "Likes dark roast."), True),
    (("dark roast", "The user hates dark roast."),
     ("dark roast", "The user doesn't hate dark roast."), False),
    # a label that already says which way needs no help from the content
    (("dislikes dark roast", "The user never did enjoy it, and will not drink it."),
     ("dislikes dark roast", "The user dislikes dark roast."), True)])
def test_a_label_from_a_model(store, a, b, same):
    dedup = Deduplicator(store, GraphOperations(store))
    dedup.deduplicate_node(claim(*a))
    assert dedup.deduplicate_node(claim(*b))[1] is not same


def test_a_model_that_gives_one_topic_two_sides():
    result = RuleBasedExtractor().extract("hello")
    ctx = result.context_node
    LLMExtractor(backend="ollama")._build_typed_nodes(
        {"preferences": [
            {"label": "dark roast", "content": "The user loves dark roast."},
            {"label": "dark roast", "content": "The user does not like dark roast."},
            {"label": "Dark roast", "content": "The user likes dark roast."}]},
        "preferences", NodeType.PREFERENCE, EdgeType.RELATED_TO, result, ctx, "s",
        ctx.created_at)
    assert [n.content for n in result.nodes if n.node_type is NodeType.PREFERENCE] == [
        "The user loves dark roast.", "The user does not like dark roast."]


def test_a_name_is_one_name_whatever_is_said_about_it(store):
    dedup = Deduplicator(store, GraphOperations(store))
    dedup.deduplicate_node(claim("Redis", "A cache the team uses.", NodeType.ENTITY))
    assert dedup.deduplicate_node(
        claim("Redis", "A cache the team no longer uses.", NodeType.ENTITY))[1] is False


@pytest.mark.parametrize("a, b, same", [
    ("PostgreSQL", "Postgres", True), ("dark raost", "dark roast", True),
    ("present tensse", "present tense", True), ("company policies", "company policy", True),
    ("on-call rota", "oncall rota", True), ("Zo\u00eb Reyes", "Zoe Reyes", True),
    ("Hey Dana", "Wow Dana", True), ("Hey Dana", "Hey Dina", False), ("Hey", "Wow", False),
    ("Java", "JavaScript", False), ("option A", "option B", False),
    ("version 2", "version 3", False), ("ticket 12345", "ticket 12354", False),
    ("sign form", "sign from", False), ("flights to Oslo", "flights from Oslo", False),
    ("light over dark", "dark over light", False), ("contact list", "contract list", False)])
def test_same_wording(a, b, same):
    assert stance.same_wording(a, b) is same
    assert stance.same_wording(b, a) is same


def test_the_semantic_layer_keeps_love_and_hate_apart(store, monkeypatch):
    # It already kept "not" apart. An embedding puts love and hate close too.
    monkeypatch.setenv("REVIEN_SEMANTIC_DEDUP", "1")
    near = {"adores a strong cup": [1.0, 0.0], "hates coffee of any kind": [0.99, 0.14],
            "stopped hating the stuff": [0.99, 0.13], "loves a good brew": [0.98, 0.17]}
    sem = _DedupVectorIndex(store, _PhraseEmbedder(near))
    dedup = Deduplicator(store, GraphOperations(store), semantic=sem)
    first, _ = dedup.deduplicate_node(claim("adores a strong cup"))
    sem.index_node(first.node_id, first.label, first.content)
    assert dedup.deduplicate_node(claim("hates coffee of any kind"))[1] is True
    assert dedup.deduplicate_node(claim("loves a good brew"))[1] is False
    assert dedup.deduplicate_node(claim("stopped hating the stuff"))[1] is False
