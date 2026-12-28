"""Mem0, Zep, Letta and Graphiti importers (docs/IMPORTING.md).

What each file becomes, that a second import changes nothing, that a fact the
source says is over leaves everyday recall and stays reachable as history,
that several users are never mixed, and that a forget survives a re-import.

tests/fixtures/memory_tools/README.md says how the files were made. The
importers' no-network checks are in tests/test_importers.py (they cover every
file in revien/importers/). Fictional names only.
"""

import json
from datetime import datetime, timezone
from pathlib import Path

import pytest
from click.testing import CliRunner

from revien.cli import main
from revien.graph.operations import GraphOperations
from revien.graph.schema import EdgeType, NodeType
from revien.graph.store import GraphStore
from revien.importers import graphiti, letta, mem0, zep
from revien.importers.base import ImportUnit, parse_iso_timestamp, run_import
from revien.ingestion.pipeline import IngestionInput, IngestionPipeline
from revien.retrieval.engine import RetrievalEngine

FIXTURES = Path(__file__).parent / "fixtures" / "memory_tools"
FILES = [
    ("mem0", mem0, "mem0_oss.json"), ("mem0", mem0, "mem0_platform.json"),
    ("zep", zep, "zep_v4.json"), ("zep", zep, "zep_v3.json"),
    ("graphiti", graphiti, "graphiti.json"),
    ("letta", letta, "letta_agent.af"), ("letta", letta, "letta_legacy.af"),
    ("letta", letta, "letta_passages.json"),
]
IDS = [name for _, _, name in FILES]


@pytest.fixture(autouse=True)
def _no_models(monkeypatch):
    monkeypatch.setenv("REVIEN_SEMANTIC", "0")
    monkeypatch.setenv("REVIEN_RERANK", "0")


@pytest.fixture
def store(tmp_path):
    s = GraphStore(db_path=str(tmp_path / "revien.db"))
    yield s
    s.close()


def fixture(name):
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


def units(module, data, tmp_path, **options):
    path = tmp_path / "export.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return list(module.iter_units(str(path), **options))


def load(module, name, **options):
    return list(module.iter_units(str(FIXTURES / name), **options))


def by_content(found):
    return {u.content: u for u in found}


def context(store, unit):
    return store.find_context_node_by_ingest_key(unit.ingest_key)


def utc(*args):
    return datetime(*args, tzinfo=timezone.utc)


def recalled(store, query, **kw):
    return " | ".join(r.content for r in
                      RetrievalEngine(store).recall(query, top_n=20, **kw).results)


# ── every file ────────────────────────────────────────────

@pytest.mark.parametrize("runtime,module,name", FILES, ids=IDS)
def test_first_import_writes_and_second_changes_nothing(runtime, module, name, store):
    first = run_import(load(module, name), IngestionPipeline(store))
    assert first.errors == [] and first.units_ingested > 0
    assert first.units_ingested + first.units_skipped_empty == first.units_seen
    for node in store.list_nodes(limit=1000):
        assert (node.origin_runtime, node.origin_source) == (runtime, "import")
    before = {n.node_id: n.model_dump() for n in store.list_nodes(limit=1000)}

    second = run_import(load(module, name), IngestionPipeline(store))
    assert (second.units_ingested, second.units_unchanged) == (0, first.units_ingested)
    assert second.units_ended == first.units_ended
    assert {n.node_id: n.model_dump() for n in store.list_nodes(limit=1000)} == before


@pytest.mark.parametrize("runtime,module,name", FILES, ids=IDS)
def test_command(runtime, module, name, tmp_path):
    db, args = tmp_path / "cli.db", [f"import-{runtime}", str(FIXTURES / name), "--db"]
    dry = CliRunner().invoke(main, args + [str(db), "--dry-run"])
    assert dry.exit_code == 0 and "nothing written" in dry.output and not db.exists()
    real = CliRunner().invoke(main, args + [str(db)])
    assert real.exit_code == 0, real.output
    line = next(x for x in dry.output.splitlines() if x.startswith("seen="))
    assert line in real.output


@pytest.mark.parametrize("module", [mem0, zep, graphiti, letta])
def test_a_file_that_is_not_the_export_is_refused_by_name(module, tmp_path):
    path = tmp_path / "other.json"
    for text in ('{"name": "Mara", "job": "keeper"}', "not json", "\xff\xfe"):
        path.write_text(text, encoding="latin-1")
        with pytest.raises(ValueError, match="other.json"):
            list(module.iter_units(str(path)))


# ── Mem0 ──────────────────────────────────────────────────

def test_mem0_oss_fields():
    found = by_content(load(mem0, "mem0_oss.json"))
    home = found["Mara lives in Bergen."]
    assert home.source_id == "mem0:memory:11111111-1111-4111-8111-000000000040"
    assert home.timestamp == utc(2025, 5, 1, 9, 30)  # its present wording's time
    assert home.timestamp_source == "import"
    assert home.metadata["metadata"] == {"topic": "home"}
    card = found["Mara has a library card."]
    assert card.session_key == "run-1"
    assert card.valid_until == utc(2025, 7, 1)  # its last day is June 30


def test_mem0_replaced_and_expired_memories_are_history(store):
    report = run_import(load(mem0, "mem0_platform.json"), IngestionPipeline(store))
    assert (report.units_ingested, report.units_ended) == (4, 2)
    found = by_content(load(mem0, "mem0_platform.json"))
    oslo = context(store, found["Mara lives in Oslo."])
    # Replaced by the Bergen memory, so over when that one was written.
    assert oslo.invalidated_at and oslo.valid_until == utc(2025, 2, 3, 9, 30)
    assert oslo.recorded_at == utc(2025, 1, 15, 18, 30)  # -08:00 in the file
    assert context(store, found["Mara lives in Bergen."]).invalidated_at is None
    now = recalled(store, "Where does Mara live?")
    assert "Bergen" in now and "Oslo" not in now
    assert "Mara lives in Oslo." in recalled(
        store, "Where does Mara live?", as_of=utc(2025, 1, 20))


def test_mem0_replaced_by_a_memory_the_file_lacks(tmp_path):
    data = fixture("mem0_oss.json")
    data["results"][0]["replaced_by"] = "not-here"
    replaced = units(mem0, data, tmp_path)[0]
    assert replaced.no_longer_true and replaced.valid_until is None


def test_mem0_schema_export_is_refused(tmp_path):
    with pytest.raises(ValueError, match="get_all"):
        units(mem0, {"full_name": "Mara", "skills": ["diving"]}, tmp_path)
    with pytest.raises(ValueError, match="get_all"):
        units(mem0, [{"full_name": "Mara"}], tmp_path)


def test_mem0_says_what_is_missing(tmp_path, capsys):
    page = fixture("mem0_platform.json")[0]
    page["relations"] = [{"source": "mara", "relationship": "lives_in", "target": "oslo"}]
    assert len(units(mem0, page, tmp_path)) == 2
    err = capsys.readouterr().err
    assert "counted 4 memories and this file holds 2" in err
    assert "1 graph relation(s) were left out" in err


# ── one person's memory ───────────────────────────────────

def _two_mem0():
    data = fixture("mem0_oss.json")
    data["results"].append({"id": "t1", "memory": "Theo keeps bees.", "user_id": "theo"})
    data["results"].append({"id": "a1", "memory": "Agent note.", "agent_id": "helper"})
    return data


def _two_graphiti():
    data = fixture("graphiti.json")
    data["episodes"].append({**data["episodes"][0], "uuid": "e-theo",
                             "group_id": "theo", "content": "Theo keeps bees."})
    return data


def _two_zep():
    data = fixture("zep_v4.json")
    data["episodes"].append({**data["episodes"][0], "uuid": "e-theo",
                             "user_uuid": "theo", "content": "Theo keeps bees."})
    return data


@pytest.mark.parametrize("module,build,mine,flag", [
    (mem0, _two_mem0, "mara", "--user"),
    (graphiti, _two_graphiti, "mara", "--group"),
    (zep, _two_zep, "11111111-1111-4111-8111-000000000001", "--user"),
])
def test_several_users_are_never_mixed(module, build, mine, flag, tmp_path, capsys):
    with pytest.raises(ValueError) as refused:
        units(module, build(), tmp_path)
    assert flag in str(refused.value) and "'theo'" in str(refused.value)
    kept = " ".join(u.content for u in units(module, build(), tmp_path, owners=[mine]))
    assert kept and "bees" not in kept and "Agent note" not in kept
    both = " ".join(u.content for u in
                    units(module, build(), tmp_path, owners=[mine, "theo"]))
    assert "bees" in both
    with pytest.raises(ValueError, match="nobody"):
        units(module, build(), tmp_path, owners=["nobody"])


def test_refusing_several_users_writes_nothing(tmp_path):
    path, db = tmp_path / "two.json", tmp_path / "two.db"
    path.write_text(json.dumps(_two_mem0()), encoding="utf-8")
    result = CliRunner().invoke(main, ["import-mem0", str(path), "--db", str(db)])
    assert result.exit_code == 1 and not db.exists()
    result = CliRunner().invoke(
        main, ["import-mem0", str(path), "--db", str(db), "--user", "theo"])
    assert result.exit_code == 0 and "ingested=1" in result.output


# ── Zep and Graphiti ──────────────────────────────────────

@pytest.mark.parametrize("module,name", [
    (zep, "zep_v4.json"), (zep, "zep_v3.json"), (graphiti, "graphiti.json")])
def test_facts_carry_their_period_and_entities(module, name, store):
    run_import(load(module, name), IngestionPipeline(store))
    found = by_content(load(module, name))
    oslo = context(store, found["Mara lives in Oslo."])
    assert (oslo.valid_from, oslo.valid_until) == (utc(2020, 5, 1), utc(2025, 2, 1))
    assert oslo.invalidated_at is not None
    linked = {store.get_node(e.target_node_id).label
              for e in store.get_edges_for_node(oslo.node_id)
              if e.edge_type == EdgeType.RELATED_TO and e.source_node_id == oslo.node_id}
    assert {"Mara", "Oslo"} <= linked

    bergen = context(store, found["Mara lives in Bergen."])
    assert bergen.valid_from == utc(2025, 2, 1)
    assert bergen.valid_until is None and bergen.invalidated_at is None

    # Retired by the tool, which never says since when: no end is made up.
    plan = context(store, found["Mara plans to rent a flat in Bergen."])
    assert plan.invalidated_at is not None and plan.valid_until is None

    # A name is shared vocabulary: it outlives the facts that end.
    for entity in store.list_nodes(node_type=NodeType.ENTITY, limit=100):
        assert entity.invalidated_at is None and entity.valid_until is None

    now = recalled(store, "Where does Mara live?")
    assert "Mara lives in Bergen." in now
    assert "Mara lives in Oslo." not in now and "rent a flat" not in now
    then = recalled(store, "Where does Mara live?", as_of=utc(2023, 1, 1))
    assert "Mara lives in Oslo." in then and "Mara lives in Bergen." not in then


# An episode a fact was taken from is text only: the fact has a lifecycle, and
# a copy extracted from the episode would outlive it.

def _espresso(ended=True, facts=True):
    """Two Graphiti episodes: "e1" with a fact taken from it, "e2" with none."""
    when = {"group_id": "g", "created_at": "2025-01-01T00:00:00Z"}
    episode = {**when, "name": "m", "source": "text", "valid_at": "2025-01-01T00:00:00Z"}
    return {
        "episodes": [
            {**episode, "uuid": "e1", "content": "I prefer espresso."},
            {**episode, "uuid": "e2", "content": "We decided to use the north harbor entrance."}],
        "nodes": [{**when, "uuid": "n1", "name": "Mara"},
                  {**when, "uuid": "n2", "name": "espresso"}],
        "edges": [{
            **when, "uuid": "f1", "name": "PREFERS", "fact": "Mara prefers espresso.",
            "source_node_uuid": "n1", "target_node_uuid": "n2", "episodes": ["e1"],
            "valid_at": "2025-01-01T00:00:00Z",
            "invalid_at": "2025-06-01T00:00:00Z" if ended else None,
        }] if facts else [],
    }


def _live_claims(store, text):
    return [n for n in claims(store, text)
            if n.invalidated_at is None and n.node_type != NodeType.CONTEXT]


def test_an_ended_fact_does_not_come_back_from_its_episode(tmp_path, store):
    run_import(units(graphiti, _espresso(), tmp_path), IngestionPipeline(store))
    assert not _live_claims(store, "espresso")
    engine = RetrievalEngine(store)
    now = [r.content for r in engine.recall("What does Mara prefer, espresso?").results]
    assert not any("prefer" in text for text in now)
    # The words themselves are kept, and so is the fact, inside its period.
    [episode] = [n for n in claims(store, "I prefer espresso.")]
    assert episode.node_type == NodeType.CONTEXT and episode.invalidated_at is None
    then = recalled(store, "What does Mara prefer, espresso?", as_of=utc(2025, 3, 1))
    assert "Mara prefers espresso." in then


def test_an_episode_no_fact_came_from_is_read_as_before(tmp_path, store):
    found = {u.source_id: u.text_only for u in units(graphiti, _espresso(), tmp_path)}
    assert found == {"graphiti:episode:e1": True, "graphiti:episode:e2": False,
                     "graphiti:fact:f1": False}
    run_import(units(graphiti, _espresso(), tmp_path), IngestionPipeline(store))
    assert any(n.node_type == NodeType.DECISION for n in _live_claims(store, "north harbor"))


def test_which_episodes_a_fact_came_from(tmp_path, capsys):
    def text_only(data):
        return {u.source_id for u in units(graphiti, data, tmp_path) if u.text_only}
    # Graphiti's link from the episode's side is enough.
    data = _espresso()
    data["edges"][0]["episodes"] = []
    assert not text_only(data)
    data["episodes"][0]["entity_edges"] = ["f1"]
    assert text_only(data) == {"graphiti:episode:e1"}
    # A fact the file lacks, or one with no words, replaces nothing.
    data["episodes"][0]["entity_edges"] = ["not-here"]
    assert not text_only(data)
    data = _espresso()
    data["edges"][0]["fact"] = " "
    assert not text_only(data)
    assert {u.content for u in load(zep, "zep_v4.json") if u.text_only} == {
        "User: I just moved from Oslo to Bergen."}
    capsys.readouterr()
    data = _espresso()
    data["edges"][0]["episode_uuids_truncated"] = True
    text_only(data)
    assert "1 facts name only some of the episodes" in capsys.readouterr().err


def test_facts_that_arrive_later_replace_what_was_extracted(tmp_path, store):
    """Imported before the tool had read them, two episodes say the same thing.
    Once both have facts, neither still speaks for the extracted copy."""
    before, after = _espresso(facts=False), _espresso(ended=False)
    for data in (before, after):
        data["episodes"][0]["content"] = "Jonas Berg asked me. I prefer espresso."
        data["episodes"].append({**data["episodes"][0], "uuid": "e3"})
    after["edges"][0]["episodes"].append("e3")
    pipe = IngestionPipeline(store)
    run_import(units(graphiti, before, tmp_path), pipe)
    extracted = _live_claims(store, "espresso")
    names = store.list_nodes(node_type=NodeType.ENTITY, limit=100)
    assert extracted and any("Jonas" in n.label for n in names)
    report = run_import(units(graphiti, after, tmp_path), pipe)
    assert report.units_unchanged == 3
    for old in extracted:
        node = store.get_node(old.node_id)
        assert node.metadata["_invalidated_reason"] == "stated_by_source"
    assert [n.content for n in _live_claims(store, "espresso")] == ["Mara prefers espresso."]
    # A name is shared vocabulary: it stays.
    assert all(store.get_node(n.node_id).invalidated_at is None for n in names)
    # Nothing is written the next time.
    stored = {n.node_id: n.model_dump() for n in store.list_nodes(limit=1000)}
    run_import(units(graphiti, after, tmp_path), pipe)
    assert {n.node_id: n.model_dump() for n in store.list_nodes(limit=1000)} == stored
    episode = context(store, units(graphiti, after, tmp_path)[0])
    ops = [a["op"] for a in store.get_node_audit(episode.node_id)]
    assert ops.count("text_only") == 1


@pytest.mark.parametrize("keep", ["pinned", "revived", "said elsewhere"])
def test_text_only_spares_what_a_person_or_another_source_keeps(keep, tmp_path, store):
    pipe = IngestionPipeline(store)
    run_import(units(graphiti, _espresso(facts=False), tmp_path), pipe)
    [claim] = _live_claims(store, "espresso")
    if keep == "pinned":
        store.update_node(claim.node_id, pinned=True)
    elif keep == "revived":
        pipe.ops.invalidate_node(claim.node_id, reason="x")
        pipe.ops.revive_node(claim.node_id, reason="wanted")
    else:
        pipe.ingest(IngestionInput(source_id="mcp", content="I prefer espresso."))
    run_import(units(graphiti, _espresso(), tmp_path), pipe)
    assert store.get_node(claim.node_id).invalidated_at is None


def test_a_text_only_episode_that_changes_stays_text_only(tmp_path, store):
    pipe = IngestionPipeline(store)
    run_import(units(graphiti, _espresso(), tmp_path), pipe)
    data = _espresso()
    data["episodes"][0]["content"] = "I prefer espresso. We decided to use Postgres."
    run_import(units(graphiti, data, tmp_path), pipe)
    assert not _live_claims(store, "espresso") and not _live_claims(store, "Postgres")
    assert any("Postgres" in n.content for n in store.list_nodes(
        node_type=NodeType.CONTEXT, limit=100))


def test_a_text_only_episode_never_displaces_a_live_fact(store, monkeypatch):
    monkeypatch.setenv("REVIEN_CSL", "1")
    pipe = IngestionPipeline(store)
    live = fact("zep:fact:1", "My favorite color is blue.", timestamp=utc(2025, 1, 1))
    said = fact("zep:episode:2", "My favorite color is green.",
                timestamp=utc(2025, 6, 1), text_only=True)
    run_import([live, said], pipe)
    assert context(store, live).invalidated_at is None
    said.content = "My favorite color is green now."
    run_import([said], pipe)
    assert context(store, live).invalidated_at is None


def test_text_only_input_needs_a_key_and_is_not_a_claim():
    with pytest.raises(ValueError, match="ingest_key"):
        IngestionInput(source_id="x", content="y", text_only=True)
    with pytest.raises(ValueError, match="exclude"):
        IngestionInput(source_id="x", content="y", ingest_key="k",
                       text_only=True, is_claim=True)


def test_zep_v4_episodes_and_dates(capsys):
    found = by_content(load(zep, "zep_v4.json"))
    said = found["User: I just moved from Oslo to Bergen."]
    assert said.timestamp == utc(2025, 2, 3, 9, 30) and said.timestamp_source == "content"
    assert said.session_key and said.metadata["role_name"] == "Mara"
    assert "Assistant: Noted, Mara. How is Bergen?" in found
    assert not any("rain" in text for text in found)  # a tool's output
    # A fact was said when its episode was.
    assert found["Mara lives in Bergen."].timestamp == said.timestamp
    assert found["Mara lives in Bergen."].timestamp_source == "content"
    assert "1 entity summaries were left out" in capsys.readouterr().err


def test_zep_v3_has_only_the_time_zep_wrote_it():
    said = by_content(load(zep, "zep_v3.json"))["User: I just moved from Oslo to Bergen."]
    assert said.timestamp == utc(2026, 3, 1, 0, 0, 0, 123456)
    assert said.timestamp_source == "import"


def test_zep_hyperedge_is_one_fact():
    drove = [u for u in load(zep, "zep_v4.json") if "drove" in u.content]
    assert len(drove) == 1 and drove[0].links == ["Mara", "Oslo", "Bergen"]


def test_graph_dump_page_warns(tmp_path, capsys):
    data = {"edges": {"items": fixture("zep_v4.json")["edges"], "next_cursor": "x"}}
    assert units(zep, data, tmp_path)
    assert "one page of a longer list" in capsys.readouterr().err


@pytest.mark.parametrize("module,name,part", [
    (mem0, "mem0_oss.json", "results"), (zep, "zep_v4.json", "episodes"),
    (zep, "zep_v4.json", "edges"), (graphiti, "graphiti.json", "episodes"),
    (letta, "letta_passages.json", None)])
@pytest.mark.parametrize("bad", [
    "text", 7, None, {"uuid": "x", "fact": 5, "content": 5, "memory": 5, "text": 5}])
def test_one_bad_record_does_not_stop_the_rest(module, name, part, bad, tmp_path, store):
    good = len(units(module, fixture(name), tmp_path))
    data = fixture(name)
    (data[part] if part else data).insert(1, bad)
    report = run_import(units(module, data, tmp_path), IngestionPipeline(store))
    assert len(report.errors) == 1 and report.units_seen == good + 1


# ── Letta ─────────────────────────────────────────────────

def test_letta_agent_file():
    found = load(letta, "letta_agent.af")
    text = "\n".join(u.content for u in found)
    for left_out in ("Private:", "More human than human", "Bootup", "heartbeat",
                     "login", "memory_blocks"):
        assert left_out not in text
    turns = [u for u in found if u.metadata["kind"] == "messages"]
    assert [u.content for u in turns] == [
        "User: I sold my old bicycle today.\nAssistant: Congratulations on the sale!",
        "User: Which bus goes to the fish market?\nAssistant: Take line three."]
    assert turns[0].timestamp == utc(2025, 10, 11, 8, 0, 0, 1)
    human = by_content(found)["Name: Mara. She works at the aquarium."]
    assert human.source_id == "letta:block:harbor-helper:human"
    assert human.timestamp is None and human.metadata["exported_at"]  # no date is given
    assert sum(u.metadata["kind"] == "summary" for u in found) == 1


def test_letta_legacy_file_and_new_agent_kind(tmp_path):
    found = by_content(load(letta, "letta_legacy.af"))
    assert "User: My sister Theodora visits in May.\nAssistant: How lovely!" in found
    assert found["Name: Mara"].timestamp == utc(2025, 4, 2, 10)
    # The newer agents answer in plain text, tool call or not.
    data = fixture("letta_agent.af")
    agent = data["agents"][0]
    agent["agent_type"] = "letta_v1_agent"
    agent["messages"] = agent["messages"][5:7]
    agent["messages"][1]["content"] = [
        {"type": "reasoning", "reasoning": "hidden"}, {"type": "text", "text": "Well done."}]
    agent["messages"][1]["role"] = "approval"
    assert "User: I sold my old bicycle today.\nAssistant: Well done." in by_content(
        units(letta, data, tmp_path))


def test_letta_later_export_loses_nothing(tmp_path, store):
    """A later file has renumbered ids and lacks the oldest messages."""
    run_import(load(letta, "letta_agent.af"), IngestionPipeline(store))
    data = fixture("letta_agent.af")
    agent = data["agents"][0]
    agent["messages"] = [m for i, m in enumerate(agent["messages"]) if i in (0, 10, 11)]
    for i, m in enumerate(agent["messages"]):
        m["id"] = f"message-{i}"
    for b in data["blocks"]:
        b["id"] = "block-" + str(9 - int(b["id"][-1]))
    agent["block_ids"] = [b["id"] for b in data["blocks"]]
    report = run_import(units(letta, data, tmp_path), IngestionPipeline(store))
    assert report.units_ingested == 0 and report.units_unchanged == 3
    assert any("bicycle" in n.content for n in store.list_nodes(limit=1000)
               if n.node_type == NodeType.CONTEXT and n.invalidated_at is None)


def test_letta_messages_out_of_file_order(tmp_path):
    data = fixture("letta_agent.af")
    in_order = {u.source_id: u.content for u in units(letta, data, tmp_path)}
    messages = data["agents"][0]["messages"]
    messages.append(messages.pop(5))  # Letta appends the ones it looked up last
    assert {u.source_id: u.content for u in units(letta, data, tmp_path)} == in_order


def test_letta_two_agents_of_one_name(tmp_path, store):
    data = fixture("letta_agent.af")
    twin = json.loads(json.dumps(data["agents"][0]))
    twin.update(id="agent-1", block_ids=["block-7", "block-0"], messages=[])
    data["agents"].append(twin)
    data["blocks"].append({**data["blocks"][1], "id": "block-7", "value": "I am brisk."})
    found = units(letta, data, tmp_path)
    assert len({u.source_id for u in found}) == len(found)
    # The block they share is one memory.
    assert sum("aquarium" in u.content for u in found) == 1
    with pytest.raises(ValueError, match="--agent"):
        units(letta, data, tmp_path, agent="Other")
    other = load(letta, "letta_agent.af", agent="Second Helper")
    assert not {u.source_id for u in other} & {
        u.source_id for u in load(letta, "letta_agent.af")}


def test_letta_long_block_is_a_document_not_a_claim(tmp_path):
    data = fixture("letta_agent.af")
    data["blocks"][1]["value"] = "I am a calm assistant. " * 200
    claims_by_label = {u.metadata["label"]: u.is_claim for u in units(letta, data, tmp_path)
                       if u.metadata["kind"] == "memory block"}
    assert claims_by_label["human"] and not claims_by_label["persona"]


# ── one memory, one claim ─────────────────────────────────

def own_claim(store, unit):
    found = [n for n in store.list_nodes(limit=1000)
             if (n.metadata or {}).get("claim_of") == unit.ingest_key]
    assert len(found) == 1
    return found[0]


def test_an_imported_fact_is_in_default_recall(store):
    """Default recall leaves verbatim context out, so a fact stored only as
    context would be imported and never seen again."""
    run_import(load(mem0, "mem0_oss.json"), IngestionPipeline(store))
    results = RetrievalEngine(store).recall("Where does Mara live?").results
    assert any(r.node_type == "fact" and r.content == "Mara lives in Bergen."
               for r in results)


def test_facts_that_look_alike_are_not_merged(store):
    pipe = IngestionPipeline(store)
    texts = ["Mara lives in Oslo.", "Mara lives in Rome.", "Mara lives in Oslo."]
    found = [fact(f"zep:fact:{i}", t, is_claim=True, valid_from=utc(2020 + i, 1, 1))
             for i, t in enumerate(texts)]
    run_import(found, pipe)
    assert [own_claim(store, u).content for u in found] == texts
    # The same words, true in two periods.
    assert [own_claim(store, u).valid_from.year for u in found] == [2020, 2021, 2022]


def test_a_reworded_memory_replaces_its_old_wording(store):
    pipe = IngestionPipeline(store)
    old = fact("mem0:memory:1", "Mara lives in Oslo.", is_claim=True)
    run_import([old], pipe)
    node_id = own_claim(store, old).node_id
    new = fact("mem0:memory:1", "Mara lives in Bergen now.", is_claim=True,
               timestamp=utc(2025, 1, 1))
    report = run_import([new], pipe)
    assert report.units_ingested == 1
    claim = own_claim(store, new)
    assert claim.node_id == node_id and claim.content == new.content
    assert claim.recorded_at == utc(2025, 1, 1)
    assert "Mara lives in Oslo." not in recalled(store, "Where does Mara live?",
                                                 include_context=True)


def _claim_a_note_also_names(store):
    """An imported claim that a plain note's fact was merged into."""
    pipe = IngestionPipeline(store)
    memory = fact("mem0:memory:1", "Dark mode", is_claim=True)
    note = fact("note:b", "I always use dark mode")
    run_import([memory, note], pipe)
    shared = own_claim(store, memory)
    vouched = {p["unit_id"] for p in store.get_provenance_bulk(
        [shared.node_id])[shared.node_id]}
    assert vouched == {"item:mem0:memory:1", "item:note:b"}
    return pipe, memory, shared


def test_a_note_that_grows_does_not_rewrite_an_imported_claim(store):
    """Vouching for a claim is not owning it: only the unit that brought the
    claim may change its words."""
    pipe, memory, shared = _claim_a_note_also_names(store)
    grown = "I always use dark mode. We decided to use Postgres."
    run_import([fact("note:b", grown)], pipe)
    after = own_claim(store, memory)
    assert (after.node_id, after.label, after.content) == (
        shared.node_id, "Dark mode", "Dark mode")
    found = store.list_nodes(limit=1000)
    assert not [n for n in found if (n.metadata or {}).get("claim_of") == "note:b"]
    # The note still went through ordinary extraction.
    assert any(n.node_type.value == "decision" for n in found)


def test_a_reworded_memory_leaves_the_words_another_unit_still_says(store):
    pipe, memory, shared = _claim_a_note_also_names(store)
    for text in ("Light mode only", "Light mode on weekdays"):
        run_import([fact("mem0:memory:1", text, is_claim=True)], pipe)
        moved = own_claim(store, memory)
        assert moved.content == text and moved.node_id != shared.node_id
    old = store.get_node(shared.node_id)
    assert old.content == "Dark mode" and old.invalidated_at is None


def test_a_claim_that_grows_into_a_document_leaves_no_old_wording(store):
    pipe = IngestionPipeline(store)
    old = fact("letta:block:a:human", "Mara lives in Oslo.", is_claim=True)
    run_import([old], pipe)
    run_import([fact("letta:block:a:human", "Mara lives in Bergen now.")], pipe)
    assert own_claim(store, old).content == "Mara lives in Bergen now."


def test_a_claim_keeps_the_type_of_what_it_says(store):
    run_import([fact("mem0:memory:1", "We decided to use the north harbor entrance.",
                     is_claim=True)], IngestionPipeline(store))
    said = claims(store, "north harbor")
    assert sorted(n.node_type.value for n in said) == ["context", "decision"]


# ── validity in the pipeline ──────────────────────────────

NOW = datetime.now(timezone.utc)


def fact(key, text, **kw):
    """One hand-made unit, for what no fixture file holds."""
    return ImportUnit(source_id=key, ingest_key=key, content=text, content_type="note",
                      timestamp=kw.pop("timestamp", utc(2024, 1, 1)),
                      origin_runtime="zep", **kw)


def claims(store, text):
    return [n for n in store.list_nodes(limit=1000)
            if text in n.content and n.node_type not in (NodeType.ENTITY, NodeType.TOPIC)]


def test_a_fact_that_ended_since_the_last_import_is_retired(store):
    pipe, text = IngestionPipeline(store), "Mara works at the aquarium."
    run_import([fact("zep:fact:1", text, valid_from=utc(2023, 1, 1))], pipe)
    assert claims(store, text) and all(n.invalidated_at is None for n in claims(store, text))
    ended = fact("zep:fact:1", text, valid_from=utc(2023, 1, 1), valid_until=utc(2024, 6, 1))
    report = run_import([ended], pipe)
    assert (report.units_unchanged, report.units_ended) == (1, 1)
    for node in claims(store, text):
        assert node.invalidated_at is not None and node.valid_until == utc(2024, 6, 1)


def test_someone_who_still_says_it_keeps_it(store):
    pipe, text = IngestionPipeline(store), "We decided to use the north harbor entrance."
    run_import([fact("zep:fact:1", text)], pipe)
    pipe.ingest(IngestionInput(source_id="mcp", content=text))
    run_import([fact("zep:fact:1", text, no_longer_true=True)], pipe)
    live = [n for n in claims(store, "north harbor") if n.invalidated_at is None]
    assert any(n.node_type == NodeType.DECISION for n in live)


def test_what_a_person_brought_back_or_pinned_stays(store):
    pipe, ops = IngestionPipeline(store), GraphOperations(store)
    ended = fact("zep:fact:1", "Mara works at the aquarium.", no_longer_true=True)
    run_import([ended], pipe)
    node = context(store, ended)
    assert node.invalidated_at is not None
    ops.revive_node(node.node_id, reason="still true")
    run_import([ended], pipe)
    assert context(store, ended).invalidated_at is None

    pinned = fact("zep:fact:2", "The spare key is under the blue pot.")
    run_import([pinned], pipe)
    store.update_node(context(store, pinned).node_id, pinned=True)
    pinned.no_longer_true = True
    run_import([pinned], pipe)
    assert context(store, pinned).invalidated_at is None


def test_windows_that_are_not_windows(store):
    pipe = IngestionPipeline(store)
    backwards = fact("zep:fact:1", "Mara ran the kiosk.",
                     valid_from=utc(2024, 5, 1), valid_until=utc(2023, 5, 1))
    ahead = fact("zep:fact:2", "Mara rents a boat.",
                 valid_until=NOW.replace(year=NOW.year + 1, month=1, day=1))
    report = run_import([backwards, ahead], pipe)
    assert report.errors == [] and report.units_ended == 1
    node = context(store, backwards)
    assert (node.valid_from, node.valid_until) == (None, None) and node.invalidated_at
    assert context(store, ahead).invalidated_at is None
    with pytest.raises(ValueError, match="ingest_key"):
        IngestionInput(source_id="x", content="y", valid_from=NOW)


def test_an_ended_fact_never_displaces_a_live_one(store, monkeypatch):
    monkeypatch.setenv("REVIEN_CSL", "1")
    pipe = IngestionPipeline(store)
    live = fact("zep:fact:1", "My favorite color is blue.", timestamp=utc(2025, 1, 1))
    over = fact("zep:fact:2", "My favorite color is green.", timestamp=utc(2025, 6, 1),
                valid_until=utc(2025, 8, 1))
    run_import([live, over], pipe)
    assert context(store, live).invalidated_at is None
    assert context(store, over).invalidated_at is not None
    # The same two, the later one still true: now it does take over.
    over.valid_until, over.ingest_key, over.source_id = None, "zep:fact:3", "zep:fact:3"
    run_import([over], pipe)
    assert context(store, live).invalidated_at is not None


# ── forget ────────────────────────────────────────────────

DECIDED = "We decided to use the north harbor entrance."


def _with_decision(name, part, record):
    """The fixture with one more record that says DECIDED."""
    data = fixture(name)
    where = data
    for key in part:
        where = where[key]
    where.append({**where[0], **record})
    return data


@pytest.mark.parametrize("module,data", [
    (mem0, lambda: _with_decision("mem0_oss.json", ["results"],
                                  {"id": "d", "memory": DECIDED})),
    (zep, lambda: _with_decision("zep_v4.json", ["edges"], {
        "uuid": "d", "fact": DECIDED, "invalid_at": None, "expired_at": None})),
    (zep, lambda: _with_decision("zep_v4.json", ["edges"], {
        "uuid": "d", "fact": DECIDED})),  # a fact that is already over
    (graphiti, lambda: _with_decision("graphiti.json", ["episodes"], {
        "uuid": "d", "content": DECIDED})),
    (letta, lambda: _with_decision("letta_passages.json", [], {
        "id": "d", "text": DECIDED})),
    (letta, lambda: _with_decision("letta_agent.af", ["agents", 0, "messages"], {
        "role": "user", "content": DECIDED,
        "created_at": "2025-10-13T08:00:00+00:00"})),
], ids=["mem0", "zep", "zep-ended", "graphiti", "letta-passage", "letta-turn"])
def test_forgotten_wording_stays_out_after_a_reimport(module, data, tmp_path, store):
    run_import(units(module, data(), tmp_path), IngestionPipeline(store))
    node = next(n for n in store.list_nodes(node_type=NodeType.DECISION, limit=100)
                if "north harbor" in n.content)
    out = GraphOperations(store).forget_node(node.node_id)
    assert out["status"] == "forgotten" and out["bound_to"], out
    report = run_import(units(module, data(), tmp_path), IngestionPipeline(store))
    assert report.errors == []
    assert not [n.content for n in store.list_nodes(limit=1000)
                if "north harbor" in n.content or "north harbor" in n.label]
    # Everything else in the file is still there.
    assert report.units_unchanged > 0


def test_words_forgotten_from_a_text_only_episode_stay_out(tmp_path, store):
    """It has no claim of its own to forget, so its words are named instead."""
    pipe = IngestionPipeline(store)
    run_import(units(graphiti, _espresso(), tmp_path), pipe)
    GraphOperations(store).forget_wording("prefer espresso")
    assert not claims(store, "I prefer espresso")
    report = run_import(units(graphiti, _espresso(), tmp_path), pipe)
    assert report.errors == [] and not claims(store, "I prefer espresso")


# ── dates ─────────────────────────────────────────────────

@pytest.mark.parametrize("text,micro", [
    ("2025-02-03T09:30:00.123456789Z", 123456), ("2025-02-03T09:30:00.5Z", 500000),
    ("2025-02-03T09:30:00.120000000+00:00", 120000), ("2025-02-03T09:30:00Z", 0),
    ("2025-02-03 10:30:00.25+01:00", 250000)])
def test_fractions_of_any_length(text, micro):
    assert parse_iso_timestamp(text) == utc(2025, 2, 3, 9, 30, 0, micro)
