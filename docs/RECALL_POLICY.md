# Recall policy

Correcting a memory should not mean that an assistant reads about the correction for the rest of its days. Revien keeps how knowledge changed, because it needs that to know what is current. Whether the assistant sees any of it is for whoever runs Revien to say.

```bash
revien recall-mode                      # what is set
revien recall-mode facts_only \
    --assistant-name Orin --person-name Maya
revien recall-mode full                 # needs the owner's token
```

| Mode | Recall returns |
| --- | --- |
| `full` (default) | What it always did |
| `facts_only` | What is current, in the words it is stored with, and nothing about how it came to be |

## What `facts_only` returns

Every claim that recall finds is held against the others about the same thing, by the rules in [OBSERVATIONS.md](OBSERVATIONS.md). No observe pass is needed.

| The claim is | Returned? |
| --- | --- |
| Current | Yes. "I don't drink dark roast any more" is a fact like any other |
| Superseded by an explicit, newer correction | No. What took its place is returned instead |
| One side of a contradiction that nothing settles: a bare opposite, a correction with no known date, a `conflicts_with` edge, a pair waiting for a person's decision | Neither side |
| Telling the assistant off, or telling it how to behave | No, even where it holds a useful fact. If the same is said cleanly elsewhere, that is returned |

Nothing is reworded and nothing is cut out of a sentence. Where no clean and current source is left, the fact is held back.

A note that a model stored never outweighs what the person said. If such a note says that something has changed since, neither is returned.

Results carry no path, no metadata, no tensions and no skill proposals. Conversations, topics and skills are not facts and are left out.

`--assistant-name` and `--person-name` say what the two are called in stored notes, so that "Orin keeps forgetting" is recognised, and "Maya likes tea" and "I no longer drink tea" are about one person.

## Who can change it

The policy is kept in the database. Every process that opens the database follows it: REST, MCP, Hermes, LangChain, Ollama and the CLI. No argument of a recall changes it, and the MCP tools have none for it.

`REVIEN_RECALL_MODE=facts_only` puts one process under it as well, for a database that several clients share. The environment can only tighten. A value it does not know stops the engine from starting.

The first `revien recall-mode MODE` prints an **owner token**, once. Only its hash is stored. Without the token, under `facts_only`:

- `as_of`, original conversations, invalidated claims, tensions, debug output and `review` are refused on recall (403, or an error from the MCP tool);
- only storing, recalling, usage receipts, sync and health stay open over HTTP. Everything else is closed, reading and changing alike: nodes, lineage, audit, graph, tensions, observations, export, correct, archive, forget and the rest. The code lists what stays open, so a new route is closed until someone adds it;
- CLI commands that show memory ask for it (`REVIEN_OWNER_TOKEN`, or a prompt), and so does changing the policy.

With it (`X-Revien-Owner` over HTTP), all of these work as usual. `revien recall "coffee" --review` shows what was held back, as `superseded`, `unsettled` or `reprimand`, and the words that decided it.

Keep the token away from the assistant. If it is lost, remove the `recall_policy` row from the `store_meta` table and set the policy again.

## What this does not do

- **It guards connections, not the file.** A process that can open the database file itself, or run a shell as the user who owns it, can read or change anything in it. An assistant with that access is not held by this.
- **`POST /v1/ingest` trusts its caller on who spoke.** A client that says `"speaker": "user"` is believed.
- **The reprimand filter is a set of English rules.** It misses some, sarcasm above all, and holds back some harmless sentences. Where it cannot tell, it holds back: a sentence of the person's that addresses the assistant ("you were right about the sourdough") does not come back. Nothing is lost, and a review shows it.
- **It sees what was made into a claim.** A correction the extractor took no claim from corrects nothing.
- It does not cover what an assistant can read elsewhere, such as its own chat history or the notes `revien distill-vault` writes.

Tests: `tests/test_facts_only.py`. They try every route of the app and every command by the app's own lists.
