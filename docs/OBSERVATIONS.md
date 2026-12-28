# Observations

When someone says the same thing in several conversations, Revien holds several near-copies of it, and each competes for a place in recall. An **observation** gathers them: one sentence the person really said, in how many separate conversations they said it, and what they said against it.

Revien writes no sentence of its own, and no model takes part. It keeps what was said and who said it. What that means is for whoever reads it, and that reading is not stored.

Everything here is off until asked for.

```bash
revien dream --observe                 # gather repeated claims
revien observations                    # see them, with their evidence
revien observations --dismiss ID       # these do not belong together (--undo takes it back)
revien recall "coffee" --observations  # one result in place of the copies
```

Over HTTP: `POST /v1/consolidate {"observe": true}`, `GET /v1/observations`, `POST /v1/observations/{id}/dismiss`, and `"include_observations": true` on `POST /v1/recall`. The MCP `revien_recall` tool takes `include_observations` too.

## What is stored

Two tables. `observations` holds an id, when the group was formed, and whether a person dismissed it. `observation_claims` holds which claims are in it. There is no wording, count or verdict in the database: all of it is worked out from the claims and the stored conversations each time it is read. So an archive, a forget, a revive or a correction changes an observation at once, and a forget has no second copy to find.

## Whose words count

A claim records who said it (`said`, see the changelog). Only sentences the **person** said are evidence:

| Source of the words | Counts? |
| --- | --- |
| The person, in a conversation whose ownership is on record | Yes |
| An assistant, however often it repeats something | No |
| A speaker nobody recorded | No, and never guessed |
| A note a model saved through a store tool | No: a model worded it |
| A question the person asked | No |
| A promise ("I will let you know") | No: it says nothing about the person |

The count is of separate **conversations** (the `session_key`, else the capture's own unit). Ten messages of one chat count once. An observation needs two (`REVIEN_OBSERVATION_FLOOR`).

## When is it the same thing?

Revien reads four things from a sentence: about whom, which thing, for or against, and with which qualifier. Two sentences say the same when all four agree.

- A more specific statement supports a more general one: "I love smoky dark roast" is also a word for dark roast. The reverse is not so. With dislikes it runs the other way: not liking coffee is not liking iced coffee.
- The last word says what kind of thing it is. Coffee cake is not a kind of coffee.
- A qualifier is never dropped. "I like strong coffee in the morning" does not count for "I like strong coffee". It is listed beside it, with its own count.
- Names joined by an alias (`revien aliases`) are one word.
- A sentence that is not plain ("I can't live without coffee", "I love it, but not the dark one") is shown and never counted.
- With the semantic layer on, close paraphrases join a group. They are shown, and never counted for the statement.

This is a small set of English rules. It misses paraphrases, and it only sees what the extractor made a claim of.

## When they disagree with themselves

| What was said | What happens |
| --- | --- |
| **A correction** says something changed: "I don't drink it any more", "I stopped", "I no longer", "I used to" | A newer one takes the lead, however many older mentions there are. Those are listed as said before, and stop counting |
| **A bare contradiction**: "I hate dark roast" | Settles nothing, however recent. The observation is marked `contested` and both sides are shown. Someone can be in a bad mood |
| **An exception**: "I hate dark roast when I'm sick" | Stands beside the statement and is not against it |

"Newer" has to be known. Two sentences of one stored conversation are ordered by their place in it, and two conversations by when they were said. A file's modification time or an import's date does not say that. Where the order is unknown, a correction leaves the observation contested.

A `conflicts_with` or `contradicts` edge between two claims counts as a contradiction.

## When evidence goes

- An archived conversation stops counting, and counts again when it is revived.
- When the leading sentence is forgotten, another surviving one leads. With too few conversations left, the observation is not shown. Its next pass removes a group with nothing left.
- **When a correction is forgotten, the older words lead again.** Revien keeps no trace of what it was told to forget, so nothing is left to say they were ever corrected. The forget says so first: the preview lists what would lead again (`would_lead_again`), and `revien forget` offers to forget those words too (`--with-older`, or `"with_older": true` over HTTP).

## Clean-up

The retention sweep keeps what an observation cannot do without: its statement, evidence from as many conversations as it needs to stand, and one quote of each thing said against it. Other repetitions are archived or expired as before, so the count can go down to the minimum. Only the sweep keeps to this. A forget or a delete a person asks for always goes through.

Under the `facts_only` recall policy the same rules decide what is current, and a reader sees only the outcome: [RECALL_POLICY.md](RECALL_POLICY.md).

## In recall

With `include_observations`, an observation takes the place and the score of its best-ranked claim, and the other claims whose words it shows are left out. A claim it has no room for keeps its own place, so nothing that recall found goes missing. A source filter covers the evidence too. It is ignored with `as_of`: an observation says what stands now.

A reading model is not given the counts (MCP, TOON), so as not to take repetition for truth. The JSON API and the CLI show them.

## Rules, and the test for each

`tests/test_observations.py` holds a test for every rule on this page. Each fails when the code that guards the rule is taken out.
