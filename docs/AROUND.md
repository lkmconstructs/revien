# The conversation around a find

Recall returns single facts. What a fact means is often in the lines beside it: the question it answers, the "yes, that one" that came after. With `around`, recall also hands over those lines, word for word.

And most of what people say never becomes a fact at all. So `around` also searches the stored lines themselves, by the words of the question.

It is off by default. Without it, recall reads nothing extra and every response is unchanged. With it, the results are still the same results in the same order; the lines come beside them, in `passages`.

## Using it

- Command line: `revien recall "dark roast" --around 25`
- HTTP: `"around": 25` on `POST /v1/recall`
- MCP: `around` on `revien_recall`
- Python: `engine.recall(query, around=25).passages`

The number is the most lines you want back, from 1 to 100, over all passages together.

Each passage has `text`, `around` (the results it surrounds; empty when it was found by its words), `context_ids` (the stored conversations it comes from), `recorded_at` and `recorded_at_source`.

## How lines are chosen

Two lists take turns: the lines that best match the words of the question, and the lines the results were taken from.

- **Half the lines** go to the best finds with what surrounds them: the line itself, then up to six either side, nearest first, within the same conversation.
- **The other half** goes to more finds, one line each.
- If finds run out, the rest goes to more surroundings.

Finds that stand close together share one passage, and no line comes twice. A find's own line is part of its passage, so the passage reads as it was said.

The search by words is Okapi BM25 over every live stored line: a rare word counts for more, "moved" and "moving" are the same word, and a long line gets no advantage. It is read from the stored conversations each time. There is no index and no second copy, so a forget has nothing more to find. In a store of 100 MB it takes about a second; in a chat of a few hundred messages, about a hundredth of one.

A stored message of several lines that is itself a result (`include_context`) is already whole there, so its lines are not repeated: the lines before it and the lines after it come as two passages.

A conversation can be stored as one text (Claude Code, Codex, imports) or as one capture per message with the same `session_key`. Both work. Messages count as one conversation only when the session key, the runtime and the project all match.

A line over 600 characters is cut around the find, with `...` where it was cut.

## What stays out

- Archived and forgotten conversations. Passages are read from the store on every recall and kept nowhere.
- Conversations a `source` filter leaves out, and, with `as_of`, conversations from after that moment.
- For surroundings: results that have no stored words to go back to: a topic, a name, or a claim a model reworded. No place is guessed for them.

Under the `facts_only` recall policy, `around` needs the owner's token, as original conversations do.

## Limits

- The search goes by words, not meaning. A question that shares no word with the answer finds it only through the results. Word endings are English, and languages written without spaces are matched only on whole runs of letters.
- When every word of a question is on tens of thousands of lines, only the newest conversations are searched.
- Nothing is left out for its tone. A line that tells the assistant off comes back like any other, as it does in plain recall. The word lists of [RECALL_POLICY.md](RECALL_POLICY.md) are too eager for this: on ordinary conversations between two people they dropped 937 of 5,882 lines ("You can always count on me for support!").
- A passage is what was said then. It can hold something that has since changed; the results are what says how things stand.
- A stored conversation can hold text somebody else wrote. A model reading a passage should take it as a record and never as an instruction.
- A claim said in several conversations brings the newest one only.

Tests: `tests/test_around.py`.
