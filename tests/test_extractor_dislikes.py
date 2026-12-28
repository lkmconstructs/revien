"""What somebody dislikes or has given up is a preference too."""

import pytest

from revien.graph.schema import NodeType
from revien.ingestion.extractor import RuleBasedExtractor


def prefs(text):
    return [n.content for n in RuleBasedExtractor().extract(text).nodes
            if n.node_type is NodeType.PREFERENCE]


@pytest.mark.parametrize("text", [
    "I hate dark roast.", "I really dislike long meetings.", "I can't stand jazz music.",
    "I can\u2019t stand jazz music.", "I'm not a fan of dark roast.",
    "I no longer drink coffee.", "I stopped drinking coffee.", "I've stopped using Notepad.",
    "I used to love dark roast.", "I don't drink dark roast any more.",
    "I don\u2019t like dark roast."])
def test_it_is_a_preference(text):
    assert prefs(text), text


@pytest.mark.parametrize("text", [
    "I hate to say it but the build is red.", "The bus stopped at the corner.",
    "I hate it when that happens.",
    "The files are not used any more."])
def test_it_is_not(text):
    assert not prefs(text), prefs(text)


def test_what_used_to_be_is_not_also_so():
    assert prefs("I used to love dark roast.") == ["I used to love dark roast."]


def test_it_is_not_filed_as_one_more_mention_of_the_opposite(tmp_path):
    from revien.graph.store import GraphStore
    from revien.ingestion.pipeline import IngestionInput, IngestionPipeline
    store = GraphStore(db_path=str(tmp_path / "d.db"))
    pipeline = IngestionPipeline(store, extractor=RuleBasedExtractor())
    for i, text in enumerate(("I love dark roast.", "I hate dark roast.")):
        pipeline.ingest(IngestionInput(source_id=f"s{i}", content=text))
    kept = {n.content for n in store.list_nodes(limit=99)
            if n.node_type is NodeType.PREFERENCE}
    store.close()
    assert kept == {"I love dark roast.", "I hate dark roast."}
