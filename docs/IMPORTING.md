# Moving to Revien from another memory tool

Revien imports memories from **Mem0**, **Zep**, **Letta** and **Graphiti**. Each command reads a file you already have on disk. Revien never contacts the other tool, needs none of its libraries and asks for no key.

```bash
revien import-mem0 mem0.json --dry-run    # counts only, writes nothing
revien import-mem0 mem0.json
```

`import-zep`, `import-letta` and `import-graphiti` work the same way. All four are safe to run again: what has not changed is left alone, and a fact that has ended since the last import is retired. A forget holds: wording you forgot from an imported memory stays out when you import the file again (`docs/FORGET_SPEC.md` §6).

Letta is the only one of the four that writes an export file. For the others, a few lines with the tool's own library save its records, and those lines run on your machine under your account with that tool.

## Getting the file

### Mem0

Save what `get_all()` returns. (Mem0's "memory export" is a different thing: it fills in a schema you write, and carries no ids or dates. Revien refuses it.)

Open source:

```python
# mem0-oss
import json
from mem0 import Memory

memory = Memory()  # or Memory.from_config(...), the way your app builds it
found = memory.get_all(filters={"user_id": "YOU"}, top_k=100000, show_expired=True)
json.dump(found, open("mem0.json", "w"))
```

`get_all()` stops at 20 memories unless `top_k` says otherwise (mem0ai 2.x). On 1.x, call `memory.get_all(user_id="YOU", limit=100000)`.

Platform:

```python
# mem0-platform
import json
from mem0 import MemoryClient

client, pages = MemoryClient(api_key="..."), []
while not pages or pages[-1]["next"]:
    pages.append(client.get_all(filters={"user_id": "YOU"}, show_expired=True,
                                page=len(pages) + 1, page_size=200))
json.dump(pages, open("mem0.json", "w"))
```

### Zep

```python
# zep-v4
import json
from zep_cloud import Zep

graph, mine = Zep(api_key="...").graph, "YOUR-USER-UUID"
part = lambda listing: [json.loads(record.json()) for record in listing]
json.dump({"episodes": part(graph.episode.list(mine, page_size=100)),
           "nodes": part(graph.node.list(mine, page_size=100)),
           "edges": part(graph.edge.list(mine, page_size=100))},
          open("zep.json", "w"))
```

With zep-cloud 3.x:

```python
# zep-v3
import json
from zep_cloud import Zep

graph, me = Zep(api_key="...").graph, "YOUR-USER-ID"

def every(listing):
    found = []
    while page := listing(me, limit=100, **({"uuid_cursor": found[-1].uuid_} if found else {})):
        found += page
    return [json.loads(record.json()) for record in found]

episodes = graph.episode.get_by_user_id(me, lastn=100000).episodes or []
json.dump({"episodes": [json.loads(e.json()) for e in episodes],
           "nodes": every(graph.node.get_by_user_id),
           "edges": every(graph.edge.get_by_user_id)},
          open("zep.json", "w"))
```

### Graphiti

```python
# graphiti
import asyncio, json

async def save(graphiti, group_ids):  # your own Graphiti(...) and group ids
    part = lambda found: [json.loads(r.model_dump_json(
        exclude={"name_embedding", "fact_embedding"})) for r in found]
    json.dump({
        "episodes": part(await graphiti.nodes.episode.get_by_group_ids(group_ids)),
        "nodes": part(await graphiti.nodes.entity.get_by_group_ids(group_ids)),
        "edges": part(await graphiti.edges.entity.get_by_group_ids(group_ids)),
    }, open("graphiti.json", "w"))

# asyncio.run(save(graphiti, ["YOU"]))
```

### Letta

Export the agent as an agent file (`.af`): "Export Agent" in Letta's Agent Development Environment, or `client.agents.export_file(agent_id=...)`. That file holds the memory blocks and the messages still in the agent's context. It does **not** hold archival memory, so save that beside it and import both files:

```python
# letta-passages
import json
from letta_client import Letta

client, passages = Letta(api_key="..."), []
while page := client.agents.passages.list(
        "agent-...", limit=100, **({"after": passages[-1]["id"]} if passages else {})):
    passages += [json.loads(p.model_dump_json(exclude={"embedding", "embedding_config"}))
                 for p in page]
json.dump(passages, open("passages.json", "w"))
```

```bash
revien import-letta agent.af
revien import-letta passages.json
```

Letta Code no longer writes agent files; its agents keep their memory as Markdown in a git repository, which `import-letta` does not read.

## What comes across

| | Becomes | Date it carries |
|---|---|---|
| Mem0 memory | one memory | when Mem0 last wrote it |
| Zep / Graphiti episode | one memory, its words verbatim; text only if a fact in the file came from it | its reference time |
| Zep / Graphiti fact | one memory, linked to both entities | when its episode was said, else when the tool recorded it |
| Letta memory block | one memory | when it was last edited (older files only) |
| Letta messages | one memory per turn: what you said and the answer | when it was said |
| Letta archival passage | one memory | when Letta stored it |

The source's own id, user, agent, tags, categories and metadata are kept with each memory.

**Facts that ended.** Zep and Graphiti record when a fact started and stopped being true. Revien keeps that period, so `revien recall --as-of 2025-03-01 "..."` finds what was true then, and everyday recall leaves out what is over. When the tool says a fact is over but not since when, it is kept and marked as over, with no end date made up. An expired or replaced Mem0 memory is treated the same way.

**Episodes the tool already read.** When the file holds a fact taken from an episode, Revien keeps that episode's full words and takes no facts of its own from them. Otherwise "I prefer espresso." would come back from the old message after the tool had ended that fact. The cost: something the episode says that the tool never made a fact of is found only when you ask for full text (`include_context`). Such an episode has no fact of its own to forget either: `revien forget --wording "..."` removes words from it. Episodes no fact came from are read by Revien as usual. If you imported an episode before the tool had read it, the next import that holds its facts retires what Revien had taken from it, except what you pinned or brought back and what another source also says. This goes by the links in the file, so save episodes and facts together; Zep can cut a fact's list of episodes short, and the command says so when it has.

**More than one user.** Revien holds one person's memory. A Mem0 or Zep file with several users, or a Graphiti file with several groups, is refused until you say which are yours: `--user ID` or `--group ID`, repeated if you have more than one. Records from Zep's 2.x and 3.x libraries do not say whose they are, so save one user to a file. Agents are not users: every agent in a Letta file comes in.

## What does not

- **All four:** embeddings (Revien makes its own) and scores.
- **Mem0:** the history of a memory's earlier wordings, and graph relations (1.x), which have no id or date.
- **Zep and Graphiti:** entity summaries and attributes, observations, thread summaries, communities and sagas. The tools write those from the facts and episodes, which do come across. Messages from tools and system prompts.
- **Letta:** system prompts, tool calls and results, the agent's private reasoning, attached files, and messages Letta had already dropped from the agent's context. If Letta summarised those, the summary comes in.

The command says so when it leaves out records it found in the file.

## Good to know

- **A plain `revien recall` returns** Mem0 memories, Zep and Graphiti facts, Letta passages and Letta blocks of up to 2,000 characters. Letta turns, longer blocks and episodes no fact came from are conversations and documents: recall returns what Revien extracts from them, and their full text on request (`include_context` over MCP and REST), as with a ChatGPT import.
- **Rewording.** When a memory's wording has changed in the source, the next import rewrites it here. Names Revien picked up from the old wording stay. A memory you deleted in the source stays here: the file no longer mentions it, and Revien does not guess why.
- Letta numbers its ids afresh in every file, so an agent is recognised by its name. If two of your agents share a name, import one of them with `--agent "Another name"`; otherwise each would overwrite the other's blocks.
