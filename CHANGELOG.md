# Changelog

All notable changes to Revien are documented here. Format follows
[Keep a Changelog](https://keepachangelog.com/); this project uses semantic versioning.

## [Unreleased]

### Added: the conversation around a find
- `around` on `/v1/recall`, `RetrievalEngine.recall()` and the MCP recall tool, and `revien recall --around N`, also return up to N lines of the stored conversations around the results, word for word, in `passages`. Off by default, and without it recall and every response are unchanged. The results are the same with it.
- Also searches the stored lines themselves by the words of the question, because most of what is said never becomes a claim. Half the lines go to finds with their surroundings, half to more finds. Nothing is indexed or copied.
- Works for a session stored as one text and for a chat captured message by message under one session key.
- Leaves out archived conversations and those a source filter or `as_of` excludes. Under `facts_only` it needs the owner's token.
- Rules and limits: `docs/AROUND.md`. Tests: `tests/test_around.py`.

### Fixed: "I don't like dark roast" was filed under "I love dark roast"
- **What was wrong.** A claim's label is often only its topic, and dedup compared labels. So "I don't like dark roast" became one more mention of "I love dark roast", "Never use semicolons" of "Always use semicolons", and the claim that came second was not kept (the stored conversation still had it). The guard against this covered near-identical labels, not identical ones.
- **Some were turned round before that.** The extractor's patterns start at the verb: "I didn't like dark roast" was stored as "like dark roast", and "we stopped using Redis" as "using Redis". A match now takes the start of its clause along when what stands there turns it round.
- **Neighbours merged too.** The near-identical match went by edit distance alone: oat milk into soy milk, "ship on Friday" into "ship on Monday", port 8081 into port 8080, Rust into Redis. Two labels now also have to be the same words, give or take an accent, a plural, an article, a greeting ("Hey Dana", "Wow Dana"), a doubled letter or two swapped ones. Labels in other scripts (Cyrillic, Japanese) all counted as equal; they no longer do.
- **Repeats still merge:** "I like dark roasts", "I do not like dark roast" after "I don't like dark roast", "Avoid" after "Never use". A misspelling that is neither a doubled nor a swapped letter, and one more word ("working from home on Fridays"), now make a claim of their own.
- **Also the same:** two sides of one topic in one text (both extractors), and the opt-in semantic layer, which kept "not" apart but not love and hate. Recall starts from every live claim with the label asked for, so both sides come back.
- **Memories stored before this** stay as they are. A keyed source (a session, an import) that has grown and is read again gets the missing claim; a claim that was stored turned round stays beside the right one until it is forgotten or archived.
- English word lists, no model: `revien/ingestion/stance.py`. Tests: `tests/test_same_topic_other_claim.py`.

### Added: a recall policy, `facts_only`
- **What it is.** `revien recall-mode facts_only` makes every recall of a database answer with what is current and leave out how it came to be: no superseded statement, neither side of an open contradiction, no conflict marker, no original conversation, and no sentence that tells the assistant off or tells it how to behave. What replaced a superseded claim is returned in its place. Nothing is reworded: where no clean, current source is left, the fact is held back. The default is `full`, and with it nothing changes.
- **It is kept in the database,** so REST, MCP, Hermes, LangChain, Ollama and the CLI all follow it. `REVIEN_RECALL_MODE=facts_only` tightens one process.
- **The owner's token.** Printed once, stored as a hash. Without it, `as_of`, original conversations, invalidated claims, tensions, debug output and review are refused, and so are all other routes and commands that show memory. `X-Revien-Owner` / `REVIEN_OWNER_TOKEN` carry it.
- **Review.** `review` on `/v1/recall`, `revien recall --review`: how each result stands (`current`, `superseded`, `unsettled`, `reprimand`) and which words decided that.
- Limits, the reprimand filter's above all: `docs/RECALL_POLICY.md`. Tests: `tests/test_facts_only.py`.

### Added: a forget says what it brings back
- Forgetting a correction ("I no longer drink it") makes the older words it corrected lead again, because no trace of a forgotten claim is kept. The preview lists them (`would_lead_again`), the result says so (`leads_again`), and `revien forget` offers to forget them too (`--with-older`, `"with_older": true`).
- **Retention.** The sweep keeps what an observation cannot do without: enough separate evidence for it to stand, and what speaks against it (`kept_for_observations`). Not every repetition, and never against a forget or a delete.

### Added: observations, repeated memories in the person's own words
- **What it is.** `revien dream --observe` (`POST /v1/consolidate {"observe": true}`) groups claims a person made in at least two separate conversations (`REVIEN_OBSERVATION_FLOOR`). `revien observations` / `GET /v1/observations` shows each: one sentence they said, the count of conversations, the evidence, and what they said against it. `include_observations` on `/v1/recall`, `RetrievalEngine.recall()` and the MCP recall tool, and `revien recall --observations`, answer with one in place of its claims. All of it is off by default, and without it recall and every response are unchanged.
- **Nothing is written about the person.** Two new tables hold ids only. The sentence, the count and the verdict are read from the stored conversations each time, so archive, revive, forget and correct change them at once.
- **What counts.** Only the person's own words. Not an assistant's, not an unknown speaker's, not a note a model stored, not unproven ownership.
- **Corrections.** A newer sentence that says something changed ("not any more", "I stopped") leads over any number of older ones. A bare contradiction, however recent, makes it `contested`. A qualified exception is listed beside it.
- The reading model is not given the counts (MCP, TOON). Rules and limits: `docs/OBSERVATIONS.md`. Tests: `tests/test_observations.py`.

### Added: dislikes and changes of mind are extracted
- "I hate ...", "I dislike ...", "I can't stand ...", "I'm not a fan of ...", "I no longer ...", "I stopped ...", "I used to ..." and "I don't ... any more" (first person) become preference claims. They were left out before, and "I used to love dark roast" was stored as "love dark roast". The label of such a claim is the whole statement, so dedup does not merge "I hate dark roast" into "I love dark roast". The rule-based extractor only. Tests: `tests/test_extractor_dislikes.py`.

### Added: a claim records who said it
- **What was missing.** Every capture path that knew the role of a message joined the messages into one `User: ...` / `Assistant: ...` text, and the claims taken from it carried no speaker. An assistant repeating something about a person could not be told apart from the person saying it.
- **What is recorded.** A new table, `said`, holds one row per claim, stored conversation and speaker (`user` or `assistant`), with the position of the sentence in the conversation's stored text. It holds no words. No row means the speaker is unknown.
- **Unknown is never guessed.** The speaker is handed over by the code that knows it, and is never read from a `User:` prefix. A claim gets a speaker only where its wording is found, word for word, in that speaker's messages: one a model reworded stays unknown. So do `>` quotes and fenced code inside a person's message, Claude Code's own conversation summaries and command output (which it stores as user messages), messages with any other role, and everything another memory tool worded (Mem0 memories, Zep and Graphiti facts, Letta blocks, passages and summaries).
- **Paths that hand it over:** Claude Code, Codex, Hermes turns, Ollama, LangChain, the OpenAI adapter, watched chat logs with role fields, and the ChatGPT, Claude.ai, Letta, Zep and Graphiti importers. The MCP and Hermes store tools record `assistant`: a model wrote the note, whoever it is about. `POST /v1/ingest` takes `messages` (`[{"role", "content"}]`, in place of `content`) or `speaker`; `revien ingest` takes `--speaker`. Left out, the speaker is unknown.
- **Positions stay on their words.** A trigger drops a position whenever the text it points into changes, whichever code changed it. A forget, a refresh and an edit put it back where the same sentence still stands as often as before.
- **Memories stored before this** have no speaker. A keyed source (a session, an import) that is read again is read through once more to record it, even when its text is unchanged; `revien sync reset` or running the import again does that. Live captures cannot be read again and stay unknown.
- Recall, extraction, dedup and every existing response are unchanged. For adapter authors: build a text with `spoken.compose()` or `spoken.said_by()`, or pass `IngestionInput.spoken` (`revien/ingestion/spoken.py`). Tests: `tests/test_spoken.py`.

### Added: importers for Mem0, Zep, Letta and Graphiti
- **`revien import-mem0`, `import-zep`, `import-letta`, `import-graphiti`** read a JSON file and run it through the ingestion pipeline like the ChatGPT, Claude.ai and Readwise importers: deny list, forget gate, `--dry-run`, `--limit`, `--override-suppressed`, and a second import of the same file changes nothing. No dependency and no network call is added. Letta writes an export file (`.af`; a saved list of its archival passages is read too). Mem0, Zep and Graphiti write none, so the file is their own listing calls saved as they came; `docs/IMPORTING.md` has the scripts, what comes across and what does not.
- **Periods.** Zep's and Graphiti's `valid_at` / `invalid_at` become the claim's `valid_from` / `valid_until`. A claim its source says is over (an `invalid_at` in the past, an `expired_at`, a Mem0 expiry or `replaced_by`) is stored and soft-invalidated (`ended_in_source`): out of default recall, found by `recall --as-of` inside its period. `expired_at` says when the tool retired a fact, not when it stopped being true, so it closes no period. A later import retires a fact that has ended since. A claim another source also vouches for, a pinned node and a node a person revived are left alone.
- **Episodes are text only where the tool took facts from them.** A Zep or Graphiti episode that a fact in the file cites (or, in Graphiti, that lists the fact) is stored verbatim with its names and no extracted claims, because a claim Revien extracted from it would stay live after the tool ended the fact. Claims an earlier import extracted from it are retired (`stated_by_source`) unless pinned, revived or said by another unit. Other episodes are extracted as before.
- **One person's memory.** A Mem0 or Zep file of several users, or a Graphiti file of several groups, is refused until `--user` / `--group` names which to import.
- **Pipeline.** `IngestionInput` takes `valid_from`, `valid_until`, `no_longer_true`, `is_claim` and `text_only` (each needs an `ingest_key`). `is_claim` stores the content whole as one claim node of its unit, never merged with a similar one and rewritten in place when the unit's wording changes (only by the unit that brought it: one that merely vouches for it never rewrites it, and wording another unit vouches for stays as that unit's); without it an imported fact would exist only as verbatim context, which default recall leaves out. Defaults unchanged. The importers' `parse_iso_timestamp` now reads fractions of a second of any length on every supported Python.
- `origin_runtime` accepts `mem0`, `zep`, `letta` and `graphiti`. Tests: `tests/test_memory_tool_importers.py`; the four are also in the forget re-capture tests.

### Added: archive a conversation with what only it vouched for
- **An API caller can name its item.** `POST /v1/ingest` takes `ingest_key`, the caller's own stable name for one item (a saved chat turn, say). A capture that carries one is a unit: every node it writes or merges into is recorded under `item:rest:<key>` in `node_provenance`, and the response returns that `unit_id`. The key is stored as `rest:<key>`, a namespace no adapter, import or skill uses, so a caller cannot name another source's key and refresh its stored conversation; and a keyed API capture never adopts an older unkeyed context node with the same `source_id` (the pre-R3 adoption path stays for the adapters). A blank key, one over 512 characters or one holding a control character is a 400. The same key sent again takes the keyed-refresh path: the same bytes are a no-op, changed bytes refresh that item. Without a key, a capture is a shared-channel capture exactly as before.
- **`POST /v1/nodes/{id}/archive`** archives a context node (the stored text of a conversation or turn) and every node its unit vouched for that no other live unit vouches for, decided from `node_provenance` alone; edges and text never decide. A unit is live when it has a stored record (a context node) that is not archived; a unit with no stored record to look at counts as live. Kept, and listed with the reason: pinned (`pinned`), curated (`curated`), unproven ownership (`unproven`), entities and topics (`name_or_topic`), another live unit vouches for it (`vouched_elsewhere`, with `by`), and nodes an edge joins to the conversation that have no ownership record at all (`hand_added`) or only an unproven one (`unproven`). Nodes of the unit already archived for another reason are listed under `already_archived`. The answer names the unit(s), lists what was archived and kept, and its counts are the lists' lengths. It is not forget and not delete: content is kept, no forget record is written, nothing is scrubbed; each node it takes gets an `archive` audit entry and `_invalidated_reason: conversation_archive` with `_archived_with: <context node id>`. A repeat changes nothing and answers the same. A node that is not a context node is a 409 (`not_a_conversation`); a context node with no recorded owner (saved before ownership was recorded) is archived on its own (`archived_node_only`). A context node already invalidated on its own keeps its time and reason and is marked, so the undo finds it. `POST /v1/nodes/{id}/invalidate` is unchanged.
- **`POST /v1/nodes/{id}/revive`** undoes an archive. For a conversation it revives every node marked `_archived_with` that context node, and also every node its unit vouches for that another conversation's archive took (with this unit live again, nothing archives those). A node archived for another reason (the retention sweep, a supersession, a person's own correction) stays archived and is listed under `left_archived`. Any other node is revived on its own. Each revived node keeps its id, edges and history, carries `_revived_with: <id>`, and its `revive` audit entry keeps the archive in the trail. A repeat changes nothing and answers the same. Both routes sit behind the mutation gate.
- **What comes back.** `conversation_archive` is not a housekeeping reason, so dedup does not revive an archived node: a re-sync of the same item merges into it and leaves it archived, and the same fact said in another item becomes a new node.
- `GraphOperations.invalidate_node` takes `archived_with` and `audit_op`, and `revive_node` takes `revived_with`; defaults unchanged. The rule lives in `revien/graph/archive.py`. Tests: `tests/test_conversation_archive.py`.

### Added
- **Extension hooks: leaf node types, one-way edge types, recall metadata, `exclude_node_types`.** An extension (or `REVIEN_LEAF_NODE_TYPES`, `REVIEN_ASYMMETRIC_EDGE_TYPES`, `REVIEN_RECALL_METADATA_NODE_TYPES`) can mark a node type as a leaf (recall can return it, the walk never expands through it), an edge type as one-way (neighbour lookups follow it source to target only), and node types whose `metadata` rides in `/v1/recall` results, with `register_leaf_node_type`, `register_asymmetric_edge_type` and `register_recall_metadata_node_type`. `POST /v1/recall` and `RetrievalEngine.recall()` take `exclude_node_types` (unknown value: 422 / `ValueError`). All sets are empty and the parameter is omitted by default: stock behaviour and wire shape are unchanged. See docs/EXTENSIONS.md.
- **Leaf anchors no longer lift personal nodes.** A node of a leaf type (`register_leaf_node_type`) is no longer counted when picking communities for the community boost, and its `alias_of` neighbours are no longer added as anchors. The MCP `revien_recall` tool takes `exclude_node_types` and returns `metadata` for listed types, as `/v1/recall` does; `revien recall` JSON/TOON and the Hermes tool return `metadata` for listed types too.

### Fixed: a fact archived for disuse and later said again comes back
- **What was wrong.** Dedup's exact and fuzzy layers matched invalidated nodes like live ones. A fact the retention sweep had archived, said again later, merged into the archived node: its access count went up, it stayed invalidated, and recall, which skips invalidated nodes, never returned it however often it was repeated. A superseded or corrected node could absorb a fresh mention the same way, so the mention vanished. (The opt-in semantic layer already skipped every invalidated node.)
- **A re-read is not a mention.** The Claude Code and Codex adapters re-read a whole growing session file on every sync, so every claim in it goes through dedup again. Dedup now tells the two apart by `node_provenance`: if the unit writing the candidate (the session, vault note, file or keyed item; a one-off capture is its own unit) already vouched for the matched node, it is a re-read and changes nothing about the node's standing. Otherwise it is a new mention.
- **What a new mention does depends on why a node was retired.** Retired by housekeeping, meaning `retention_archive` (the retention sweep) or `orphan: no edges at consolidation` (the consolidation orphan pass): the new mention is the evidence the sweep lacked, so the same node is revived, keeping its id, edges, provenance and history, and the mention merges into it. Retired by a person or a newer fact (superseded, corrected or deleted in a distilled note, a declined skill proposal, invalidated over the API, or no reason recorded): it stays retired, never absorbs the mention, and the mention becomes a new node. The list is `REVIVABLE_INVALIDATION_REASONS` in `revien/ingestion/dedup.py`. A re-read merges into the retired or archived node as before and leaves it retired, so a sync never turns a superseded claim into a new live node.
- **A live fact said again stays out of the retention sweep.** A new mention of a live node now resets its `last_referenced` (the clock the retention sweep and confidence decay read); before, only `reinforce_node` did, so a fact repeated in session after session was still archived once the window passed. A re-read and a recall leave the clock alone. `GraphOperations.touch_node(..., referenced=True)` is the new switch; its default is unchanged.
- **Which match wins.** In every layer (exact, fuzzy, semantic): a node this unit already vouched for (live first), else a live node, else an archived node that may be revived.
- **`GraphOperations.revive_node`** undoes a soft-invalidation: clears `invalidated_at`, resets `last_referenced` to now so the next sweep does not archive the node straight back, replaces the `_invalidated_*` metadata keys with `_revived_from_reason` / `_revived_from_at` beside `_revived_at` / `_revived_by` / `_revived_reason`, and writes a `revive` audit entry whose before snapshot keeps the archive in the trail. Dedup revives as `dedup:mentioned_again`. `GraphOperations.find_nodes_by_label` returns every normalized-label match, live and invalidated, so dedup can choose among them.
- Tests: `tests/test_archive_revival.py`, including a keyed growing session synced after its facts were superseded or archived (no live copies, nothing revived) and the same facts said in a second session (revived).

### Exact lane (`REVIEN_EXACT`, experimental, default off; migration 007)
- **Off unless asked.** `REVIEN_EXACT=on` (also `1`, `true`, `yes`) turns the lane on, read once when the engine is built; `RetrievalEngine(..., exact=True/False)` overrides the variable. With the switch off, nothing in it runs. With it on, a query that holds no exact signal returns the same results, scores, score breakdowns and diagnostics as with it off (tested over a varied graph, with and without the semantic layer, with the cross-encoder reranker on and off, with `debug`, `include_context` and `include_invalidated`); the one addition is that a query longer than the lane's scan bound reports the cut in `diagnostics["exact"]` (with `debug`), signal or not. It does not touch the BM25 lane, RRF, `REVIEN_SEMANTIC_SIM_FLOOR` or any default.
- **It switches on only for something exact in the query, and it does not score text.** Detected by fixed rules (no model): quoted phrases; dates (`2026-09-21`, `09/21/2026`, `9/21`, `September 21`, `Sept 21`, `Sep 21st`, `21 September 2026`, `September 2026`); names and titles (runs of capitalized words, matched against node labels; a span that includes the first word of a sentence counts only if it is an existing label; a possessive `'s` or `’s` is dropped, so `Dana's` is `Dana`; a whole query that equals a label counts, so `harbor` matches a label `harbor`); IDs and codes (`PR-1234`, `v0.3.0`, `user_id_map`, runs of 5 or more digits). Names, quotes and IDs match labels exactly, ignoring case (SQL case folding is ASCII only); whitespace is collapsed in the query only, so a stored label with a tab or repeated spaces between words does not match, and a node id typed into the query matches that node. Content is never searched. The full rules are at the top of `revien/retrieval/exact.py`.
- **A question about an entity lifts the entity; a question that only names it lifts what is connected to it.** If nothing is left of the query but the name and framing words ("who is X", "tell me about X", "what do you know about X"; `REVIEN_EXACT_FRAMING_WORDS` extends the list), the node labelled X is boosted. If the query names X and also carries other content words, a date, a quote or a code ("what did X write about Y"), X's own node is not boosted, since it would outrank the node that answers; the nodes joined to X by an edge (one hop, either direction, any live edge but `alias_of`, in scope) are boosted instead, at half a name boost, and only if they are already candidates (they are never admitted). An entity with more than 25 neighbours (`REVIEN_EXACT_NEIGHBOR_MAX`) is a hub: its neighbours' boost is scaled by 25 over the count, and dropped beyond 200. Nodes whose content mentions the label are not searched for: content is not indexed, so that would scan the whole column on every question. A quoted title or a code still lifts its own node.
- **Dates match structured fields, never text.** First `event_time_start`, `event_time_end` and `event_time_granularity`, compared as a range, at full weight: "September 21", "9/21" and "2026-09-21" land on the same memory. Then `recorded_at` (when the content was said), at half weight, as the local date in its own offset, only where `recorded_at_source` is `content`, `capture` or `import`, and only for a node `event_time` did not already match. `created_at` (ingest time) is never used, and a node with neither field is never matched by a date, whatever its text says. A date with no year matches that day in every year the graph has a dated node for (either field). A month-granularity node matches any day in its month at 0.4 of a day-exact match (week 0.6, year 0.15, fuzzy 0.1). Relative dates ("next Friday") and a month alone are not detected.
- **Detection is linear and bounded, and says when it cut.** Each detection rule reads the query once, left to right (dates used to be re-read from the start after every date found: `"on 3/4 " * 20000`, 140 KB, took 48.8 s to build; it now takes about 0.3 s to parse in full). The lane reads at most 4,096 characters of a query (`REVIEN_EXACT_SCAN_CHARS`): a longer one is read at its start and its end, 2,048 characters each (the question often comes last), each cut at whitespace so no token is split and never inside a quoted phrase (the lane's quote rule is run over the whole query and a phrase a cut would land in is left out, so the text between two quotes is never read as a title), and the two ends are read apart so nothing joins across the gap. A cut is always reported in the lane's diagnostics (`truncated: true`, `scanned_chars`, `query_chars`), whether or not a signal was found, and a query that was cut gets no whole-query label match. Codes are looked for inside labels for at most 16 codes per query (`REVIEN_EXACT_MAX_CONTAINED_CODES`; each is a pass over the label column), longest first, ties in query order; a code left out says `"contained_search": "skipped_by_cap"` and `detected["ids_capped"]` gives the count and the codes (`capped: true`), so it is never mistaken for a code that matched nothing. These bounds are the lane's own: the rest of recall reads the whole query, and with the lane off none of it runs. A date the lane has read is blanked, and the text either side of it is never joined into another date.
- **Things that look like dates and are not.** A wrong date is worse than none. A bare `a/b` with `b` in 2, 3, 4, 5, 6, 8, 10, 20 and `a <= b` is a ratio or a score (`3/4`, `8/10`, `rated 9/10`, `10/20`, `5/5`) unless something marks it as a date: it is zero-padded (`03/10`), or it has a year (`3/10/2026`), or it follows `on`, `by`, `before`, `after`, `since`, `until`, `till` or `through` (`on 3/10`, `by the 3/10`), is not followed by `of` (`through 3/4 of the book` is a fraction) and, after `by`, does not follow a verb of quantity (`reduced by 1/2`, `cut by 1/3`). Nothing else marks one: `a score of 8/10`, `the ratio of 3/4`, `out of 3/4`, `between 1/2 and 3/4 cup`, `in 8/10 cases`, `from 3/4 to 3/8` and `the week of 3/10` hold no date (write `03/10` or add a year). No date reads across a slash, a hyphen or a dot into another number: `21 September 3/4` is September 21 (not September 3), `the 3/4 May meeting` and `on 9/21 Mar` hold no May 4 and no March 21, and `1-3/4 cups`, `v1.5 May`, `Apr/May 2026` and `September 2026/27` hold no date; `mid-May 2026` is still May 2026. A ratio followed by a hyphenated unit (`on 3/4-inch pipe`) is a fraction.
- **A range is one date signal for its whole span.** Two dates joined by a hyphen, an en dash, an em dash or `to`, spaced or not (`May 5-10`, `May 5 - 10`, `Sept 21-23, 2026`, `Sept 28 - Oct 3`, `Dec 28 - Jan 3`, `21-23 September 2026`, `9/21-9/23`, `12/24 to 12/26`, `9/21/2026-9/23/2026`, `2026-09-21 to 2026-09-23`), matches every node dated inside it, first day to last. Ranges are read before single dates and only whole: both ends must be real dates, in order, at most 31 days first to last, and the ratio rule applies to the start (`1/2-3/4 cup` is two fractions). A range that breaks a rule is not a range, and its parts are read only as single dates can be, edges included: `May 10-5` and `Sept 21-45` give no date, `May 1 - June 15` gives May 1 and June 15, `May 5 to 3 pm` gives May 5. A month word with a day claim on each side is contested and gives no date at all, nor do its two claims with any other month: `on 5 March 3 people came`, `room 21 Jun 19-23`, `top 10 May 4-7`, `page 4 June 5 to 6`, `ages 5-10 May 3`, `10-11 Sept 21`, `3 May 5-10` and `28 Sept 10 June` give none (3829081 read June 21, May 10, June 4, May 3, September 21 and 3 May for some of these; 8c1d8f0 read September 10-11 and May 5-10). A claim before the month is a standalone day or the end of an ordered number range, not a time (`at 10:30 Sept 21` and `meeting at 3:00 May 6` keep their date), money (`paid $20 Apr 4 to 6` is April 4-6), a decimal, a code, a slash number or an unordered pair (`won 3-1 May 5`, `hours 9-5 May 1st` keep their date). A claim after the month is a day or a range start, never after a comma (`5 May, 3 people` is 5 May) and not a year, a time or a unit (`4 of us 6-7 May 2 pm`, `17-20 Oct 3:00`, `booked 15-16 June 5 km` keep their range; `21 Sept 4 pm` is September 21). An ordinal with `of` decides (`the 5th of May 2 tickets` is 5 May). A month after a number it cannot be the day of (`31 Sept 2026`) is not read as the month. On 30,000 templated questions with known dates (the verifier's oracle, with a range read at its end only counted as partial) 3829081 gave a wrong date for 1,140 and this gives none; it reads 25,494 right (24,026 before). A date preposition marks only the date right after it: `on Sept 21 the 3/4 mark` and `due on 9/21 the 1/2 payment` no longer read 3/4 or 1/2 as dates. A range is one signal at day granularity: a node inside the span matches as it would match one exact day, once, so a span lifts no node more than one exact day would, and the 25-match guard scales a wide span as one signal. A token made only of digits and `/`, `-`, en or em dashes (`5-10`, `21-23`, `9/21-9/23`, `555-1234`) is never a code, nor is one with a time or unit after it (`5-6pm`, `10:30-11:30`, `10-20%`): the code rule used to lift labels such as "Ages 5-10 swim class" for "what happened May 5-10". Of the 366 bare month/day forms, 316 parse with no preposition and all 366 after `on`. A bare `a/b` with `a` over 12 has no month (`24/7`, `16/9`) and is never a date. A day-first date needs a year or a month name (`21/09/2026`, `21 September`). Dotted numbers are versions, never dates (`release 2024.1.5`); year-first dates take `-` or `/`. `march`, `mar`, `may` and `jan` are words and names as well as months: they are read as a month when capitalized (`March 3`, `May 5`), after `on`, `by`, `since`, `until`, `till`, `from`, `before`, `after`, `during`, `through`, `between`, `of` or `in` (`on march 3`), or with an ordinal day or `of` (`the 5th of may`); `we march 3 miles` is not a date. Every other month name is read in any case.
- **Ordinary words are not names.** A sentence-initial single word that is a month, a weekday, a short common acronym (`OK`, `AI`), a question or function word or a generic title word (`Notes`) never counts as a name ("March is coming, what should I plant?" does not match a person labelled March), and a label made only of such words gets no boost anywhere in a question. A quoted phrase is an explicit title and bypasses that rule (not the label-sharing guard). The lists are `COMMON_WORDS` in `exact.py`; `REVIEN_EXACT_COMMON_WORDS=a,b` extends them.
- **A bounded boost, never a promotion.** A matched node gets an additive boost on top of its finished score: `min(cap, sum(cap * strength * weight))` with `cap` 0.10 (`REVIEN_EXACT_BOOST_MAX`), so a node more than the cap behind the leader cannot reach first place however exactly it matches. It shows as `score_breakdown["exact_boost"]` only on nodes it applies to. A matched node that is not already an anchor can join the anchor set, at most 5 per recall (`REVIEN_EXACT_MAX_INJECT`). It admits and never re-scores: injected anchors are walked apart from the others, so a node the other anchors already reach keeps its distance, path and score (it moves by its own boost only), and an injected anchor chooses no community for the community boost. `diagnostics["exact"]` (with `debug=True`) reports what was detected, what matched, each boost, what was injected and what moved after reranking.
- **With the cross-encoder reranker on (the default) the lane acts twice.** The boost first decides which nodes enter the reranker's head of 20. The reranker then re-sorts that head on its own scale, where the boost cannot act, so the boost is applied again after it, on the engine's scale: the head keeps the reranker's order, the head's own pre-boost scores are dealt back out down that order, the boost is added to each node's slot, and the head is re-sorted. The cap means what it means with the reranker off: a node whose slot is more than the boost below another's cannot pass it. Nodes without a boost never change order among themselves. With no boost, or the reranker off, this does not run.
- **Generic titles get little or nothing.** A matched label shared by `df` live nodes is weighted `1/df`, and 0 when `df` is over 3 (`REVIEN_EXACT_MAX_DF`). A date matching more than 25 nodes (`REVIEN_EXACT_DATE_MAX_MATCHES`) is scaled by 25 over the match count, and is reported `crowded: true` with its `matches_total`: a crowded date (`Sept 1-30` on a dense graph) still lifts the nodes that are already candidates, scaled, but admits none of its nodes to the anchor set (it used to admit 5 in node-id order).
- **With BM25 and RRF also on,** the lane still runs after anchor selection. BM25 indexes the label, so a boost that comes from label text (name, quote, code, whole-query label) is multiplied by 0.5 (`REVIEN_EXACT_BM25_LABEL_SCALE`); dates, typed node ids and neighbours are not in the BM25 score and are not scaled. That combination has not been measured; the target configuration is semantic layer, similarity floor, exact lane.
- **Migration 007 (`PRAGMA user_version` 7)** adds three indexes, `idx_nodes_label_lower` on `lower(label)`, `idx_nodes_event_time` on `(event_time_start, event_time_end)` and `idx_nodes_recorded_at` on `recorded_at`. Indexes only; no row is read or changed. It runs on connect for every database whether or not the lane is on, is idempotent, re-creates a dropped index, and was tested from databases made by v0.2.x-shaped, v0.3.0, 03217f4 and b905109 schemas and from a v6 database. Label lookups, the two date range queries and the neighbour lookup (the existing edge indexes) use indexes. A code-like token (`PR-1234`) also scans the label column once for labels that contain it as a whole word.
- **`python -m revien_bench.ab_exact`** runs recall with the lane off and on over a copy of a database and a question file, 3 times per question per mode (`--rerank on|off` sets the reranker for both), and reports Recall@10, any@10, Hit@1 and MRR per category and group with per-question ranks, for each question containing a date whether the lane's own date rule (the same function the lane boosts from) matches the gold node, on which field and at which granularity (so "the lane cannot see this" is distinguishable from "the lane missed", and a month-level gold seen by "April 2026" is not reported unseen), plus the gate in `revien_bench/AB_EXACT.md` (tie or beat switch-off on paraphrases and on every category, including name-plus-topic; and tie or beat the comparison system on names and dates together, on names alone, on dates alone and on each name/date category, each over the same questions on both sides; or the lane stays off). A date question whose gold carries no trusted date is reported separately, with a count of the ones where the lane pushed that gold down. It refuses, with exit status 2 and no numbers or verdict, when the semantic layer is not active on every recall (each response's own `semantic_active` is read, and the layer is checked again after the last recall: an embedding model that fails at first use used to leave the whole run graph-only while the report said `semantic_active=True`); `--allow-graph-only` runs a run that is graph-only throughout and says so, and still refuses one that is graph-only for only part of it. With `--rerank on` the cross-encoder must be active on every recall, and one that goes inactive part way is refused either way. A WAL database that nothing has open is copied as a file, so no `-wal` or `-shm` is left beside it (an open one is copied through SQLite's backup API, read-only); the report says whether the source's size and mtime changed or a `-wal`/`-shm` appeared during the run. It has been run on synthetic graphs only, not on any real question set.
- **Existing tests that asserted the migration chain ends at version 6** now assert 7 (`test_forget_upgrade`, `test_migration_005`, `test_origin_layer`, `test_recorded_at_source_backfill`), and `test_forget_changelog` asserts at least 6.

### Fixed (read this: ONNX Runtime 1.29+ sent telemetry to Microsoft)
- **ONNX Runtime no longer sends telemetry from a Revien process.** onnxruntime 1.29.0 and later (first released 2026-08-17, pulled in by `fastembed`) embeds Microsoft's 1DS telemetry SDK in its Linux and macOS builds (1.28 and earlier do not). Importing onnxruntime is enough, no model needs to load: about 9 seconds after the import, and again a few seconds later, it posts to `https://mobile.events.data.microsoft.com/OneCollector/1.0`: a persistent device id, OS name and version, CPU model, total memory, network type, container/VM detection and the full Python executable path (which holds the user name), and it queues events it has not sent in `~/.cache/Microsoft/DeveloperTools/.onnxruntime/` for a later process to send. `onnxruntime.disable_telemetry_events()`, which Revien called, does not stop it; only `ORT_DISABLE_TELEMETRY`, set before onnxruntime is first imported, does. `import revien` now sets `ORT_DISABLE_TELEMETRY=1` before it imports anything else, so the variable is in place for everything Revien loads, and every child process inherits it. A value you set yourself is kept (an empty one counts as unset). Values are judged as ONNX Runtime judges them: surrounding ASCII spaces, tabs and line breaks are ignored, and nothing else (a no-break space before `1` leaves the telemetry on, and is reported so). Measured on Linux with onnxruntime 1.31.0: `revien ingest` then `revien recall` in a process alive afterwards made 2 connections to Microsoft before, 0 after, and no `~/.cache/Microsoft` directory is created. `disable_telemetry_events()` still runs (it covers the Windows ETW path).
- **`ort_telemetry_disabled` is True only when the telemetry is off.** It is False when onnxruntime was imported before revien without the variable (a host application that loads onnxruntime first), or when the variable holds a value ONNX Runtime does not treat as off (it treats `1`, `true`, `yes`, `y` and `on`, in any case, as off; `0`, `false`, `no`, `off` and empty leave it on). Revien then logs one warning naming the fix: set `ORT_DISABLE_TELEMETRY=1` before importing onnxruntime. `revien status` prints `NOT disabled:` with the reason and the fix (it printed "not applicable", which now means onnxruntime is not installed); `GET /v1/semantic/status` and the benchmark sovereignty report add `ort_telemetry_problem`; the benchmark's `network_egress_zero` check fails when the telemetry is not off.
- **New gate G21 sees native egress** (`scripts/gates/check_native_egress.py`). G8 hooks Python sockets, which a C++ library bypasses; G21 runs each scenario in a fresh process with a throwaway HOME and the proxy variables pointed at a logging listener on 127.0.0.1: a negative control (a bare onnxruntime session, which must show the CONNECT whenever the installed onnxruntime carries the 1DS code), `import revien` first, and the real `revien ingest` + `revien recall` path kept alive 20 s, which must show 0 requests. A self-check first proves that a plain HTTPS request under the same proxy environment reaches the listener.
- **Events queued before this fix are not sent by Revien, and not deleted by it.** They stay in `~/.cache/Microsoft/DeveloperTools/.onnxruntime/` and any onnxruntime process without the switch sends them. Delete that folder to drop them; other applications that use onnxruntime share it, so Revien leaves it alone (TELEMETRY.md).

### Fixed
- **Nodes and edges are read by column name.** The store's readers used `SELECT *` and took each field by position. A database that ran community detection before `invalidated_at` existed has `community_id` ahead of `invalidated_at` and every later column, so the integer community id was read as `invalidated_at` and every recall that returned a node answered 500 (health still passed, because it builds no node). The readers now name their columns, so the physical order does not matter. No migration; a fresh database is unchanged.

### Forget, delete and cleanup (docs/FORGET_SPEC.md, migration 006)
- **Three verbs, never folded together, recorded by the code path.** `revien forget`, `POST /v1/nodes/{id}/forget` and `GraphOperations.forget_node` are **forget** (privacy, for one specific thing): the node and its wording are scrubbed from every copy Revien keeps, and a content-free forget record keeps that wording out of later captures of the same source. `DELETE /v1/nodes/{id}`, `POST /v1/retention/sweep` and LangChain `clear()` are **delete**: one content-free `delete` audit entry (actor `api:delete`, `api:retention_sweep` or `langchain:clear`) and no forget record, so the content can be captured again if its source still holds it. `GraphOperations.run_scheduled_cleanup` is **automatic cleanup**: a `cleanup` audit entry (actor `scheduler:retention`), no forget record. Nothing in Revien calls it on a schedule yet. The audit op and actor come from the code path; a `reason` or `construct_id` sent to forget is accepted and not stored.
- **Ownership is recorded when a node is written (`PRAGMA user_version` 6).** Migration 006 adds `node_provenance(node_id, unit_id, label_ok, wording_ok)`, the unit registry `capture_units` and the forget-record table `suppressions`. A unit is one source item with a stable identity: a Claude Code or Codex session, a ChatGPT, Claude.ai or OpenAI conversation, a watched file (by real path), a vault section, a skill, or (for shared channels) one capture. The Pipeline (REST ingest, MCP `revien_store`, `revien ingest`, `sync-vault`, the importers, Hermes, Ollama, LangChain and every scheduler adapter), the OpenAI adapter, skill ingest, skill proposals, vault reconcile and graph import record who wrote each node, and who merged into it and whether they vouched for its name only or its wording too. Nothing is inferred later from edges or text.
- **The upgrade never guesses.** On an existing database only a context or skill node stamped with an ingest key is recorded as its unit's own. Every other existing node gets an `unproven:` marker: it is kept, listed when a forget touches its likely unit, and never deleted on a guess. Hand-added nodes are never removed by a forget. Nothing is deleted or rewritten by the migration (tested against databases from v0.3.0, 7757085, origin/main 03217f4, origin/main b905109 and a hand-built v0.2.x-shaped schema).
- **Forget is for one specific thing.** A fact, an entity, a decision or a preference (or a named piece of wording). Forgetting a context node, the stored text of a whole conversation, session or file, or a skill is refused with "A conversation's or file's stored text is not one thing to forget. To remove it, run `revien delete <node id>`; to remove a specific secret wherever it appears, run `revien forget --wording`.", and nothing changes. There is no `cascade`: the CLI flag and the operation argument are gone, and REST answers 400 (pointing to delete) if `cascade` is sent.
- **`revien forget --wording STRING` removes a secret.** For a key, token or password that should never have been recorded: the user names the exact characters (`--wording -` reads them from standard input; `POST /v1/forget/wording` is the REST form) and only those characters go, out of every node (conversations included), every audit row (also the rows of nodes deleted, edited or refreshed away before the forget), recall queries and receipts, supersession candidates, edges, `training.db` and the `revien watch` snapshots; the vectors of cut nodes are removed and the nodes re-embedded from the cut text. Matching is raw characters and case-sensitive, not whole words (a secret sits inside `?token=...&x`), and a line break inside it does not hide it (a line break, and the indent after it, is treated as a wrap when the line before it has 20 or more characters, so a named string that coincides with such a join is cut across it: forgetting `tokenabc` cuts "token\n   abc" after a long line; after a line shorter than 20 characters the two words are two texts and are left alone). Only the whole string is cut. The half of it that a label, a preview or a context line kept where a line wrapped goes with it, in that node, its audit rows and the `revien watch` snapshots, but only where the field is a verbatim stretch of that node's content and stops exactly inside the occurrence that was cut (a prefix of the string at its end, or a suffix at its start). A piece anywhere else (an independent node whose label starts or ends with the same 8 characters, or the same node at another place) is not cut. It is reported as `partial_copy` from every surface (node fields, audit rows, plain and gzip watch snapshots) with the surface, node, field and number of characters, never the characters, and the answer is then not "gone everywhere", and a string that is not in the database changes nothing and says "Nothing was found". A string of fewer than 6 characters is refused; `--preview` counts first and says how many occurrences sit inside a longer word (`secret` in `secretary`), and those are refused until `--include-longer-words` (REST `allow_inside_words`). A string read from standard input is confirmed on the terminal (`/dev/tty`, `CONIN$`), not by `--yes`; with no terminal it asks for `--yes` after the preview. The string goes on a global denylist as keyed fingerprints only (its length, a keyed rolling hash, a keyed HMAC), checked in the pipeline, the OpenAI adapter, skills, vault reconcile, graph import and every node write, so it cannot come back from any source or session; `--override-suppressed` does not lift it, `revien restore forget:ID` does. The forget never records the string: not in the record, the audit entry (counts only), the log or the output. The denylist is read inside the write transaction (BEGIN IMMEDIATE) of every node, edge, candidate, receipt and judgment write, so a forget from another process cannot slip between the check and the insert. If `forget.key` is lost or replaced, earlier records match nothing: every capture then returns `warnings`, the daemon logs an error at start and `/v1/health` reports `forget_key: mismatch`, and no forget prints "Gone everywhere" while records are orphaned. A malformed body to `POST /v1/forget/wording` is answered 422 without repeating anything that was sent. For a leaked key, rotate it first and forget second: a forget cannot recall a copy that already left the machine (README).
- **`revien delete NODE_ID`** is the CLI for the delete verb (one content-free `delete` audit entry, no forget record); the refusal for a context node points at it, and at `--wording`.
- **The loopback probe refuses on no answer.** Something that accepts the connection and then hangs, answers an HTTP error or answers something that is not Revien's health JSON refuses `revien forget` and `revien sync reset`; only a refused connection means "no daemon". The daemon reports a new `forget_literal` feature.
- **A forget reports a copy in another source's own record.** The leftover search for a named-node forget now includes owned conversations (it counted unowned nodes only): a rare key-like word still in another source's record is named under `other_units` and `still_held_by`.
- **What a forget removes.** The node, and every sentence of the source's stored conversation that holds its wording, cut out of the context node (label, content and audit snapshots). The wording of an entity or a topic is its label ("Brigitte Vandermeer"), never the content string Revien gives it ("Entity: Brigitte Vandermeer"); the wording of a fact, decision or preference is its text. If the wording is not in the stored conversation word for word, the forget is refused, nothing changes, and the message names the context node. A node another live unit vouched for in full stays and its ownership moves to that unit; a node another live unit vouched for by name only is cut back to its label and logged (`cut_back` audit entry, `cut_back_at` in its metadata). The response counts come from the database: `removed_nodes`, `nodes_before`/`nodes_after`, `edges_before`/`edges_after`, `tombstones_created`; it also names what was cut back, kept and unproven, and the blast radius ("This forgets one node and keeps its wording out of later captures of claude-code session X.").
- **"Gone everywhere" is printed only when nothing is left.** It needs: no leftover named, no table still holding a sentence or word of the forgotten text, and no surviving node holding what was forgotten. A surviving node counts when it holds a sentence that was taken out (whoever owns it), or a word only the forgotten text used (a word that at most 2 nodes another live unit vouches for use) and nobody vouches for the node (a hand-added note, a node whose owner is unproven), or, for a node the forget cut back, cut in place or kept, a label or description of 20 or more characters that is a piece of the forgotten text. Every such node is named under `other_units` and `still_held_by`, and the response says "Forgotten from Revien". A forget also scrubs the audit snapshots (node and edge audit rows), the usage ledger (the query of every judgment of the same recall), recall receipts, supersession candidates, the distill manifest, `pending_embeds`, `vec_nodes` (even when the semantic layer is off in that process) and the rows of `training.db` about the nodes it removed, cut or kept (and any row quoting the forgotten text); clears the in-memory community labels (REST); turns `secure_delete` on, rewrites the database file and truncates the write-ahead log. The response `storage` says which of those happened. `secure_delete` is on for every connection `GraphStore` opens.
- **What a forget cannot reach is named, never hidden.** `leftovers` lists the unit's own source file (`source_file`), exports written with `revien export FILE` (`exports`), `revien watch` snapshots, or parts of one, that could not be scrubbed (`snapshots`; the others are scrubbed like the live database: removed nodes and their vectors, cut text, and the recall queries and receipts of the same recalls), nodes another unit vouched for or holding the same wording (`other_units`), and distilled vault notes (`vault_note`), and the trained scoring model in `~/.revien/models` when one exists (`neural_model`; it was fitted on queries and node labels and cannot unlearn, so every forget marks it stale in `training.db` (`model_stale: true`) and the response `model` says what happened: see the next item). A distilled note that rendered the node makes the result "forgotten from Revien", not "gone everywhere", and names the manual step: `revien distill-vault`. Revien never rewrites the vault on its own.
- **The trained ranking model is retrained, or named as stale.** Training retrains by itself when 100 retrieval signals have been logged (then every 500 more) with neural ranking on (`REVIEN_NEURAL`, or a model directory or training database passed explicitly); there is no scheduled or nightly job. A forget writes `model_stale` into the training database's `training_state`, and that is read: with the mark set the training loop retrains as soon as 100 signals exist, whatever the usual interval; a successful training run clears the mark and the process reloads the model it holds in memory. With neural ranking on, a forget retrains right away from the scrubbed signals (the daemon and a CLI forget with `REVIEN_NEURAL` set); if that cannot run (fewer than 100 signals left, or the neural extra is not installed) the model stays stale and the response says so. With neural ranking off nothing retrains it, and it stays stale until you run `POST /v1/training/run`. The response carries `model` (`neural_ranking`, `retrained`, `stale`, `note`) and `model_stale`.
- **Coming back: the denylist, bound to the origin.** A forget writes a content-free record: keyed fingerprints (HMAC-SHA256 under a random 32-byte key kept in the Revien home, `$REVIEN_HOME/forget.key`, else `~/.revien/forget.key`; owner-only where the OS allows; never in the database) of the sentences that held the wording, and of the wording itself by its form and length in words, together with the identity of the source it was forgotten from. A capture from that source keeps the wording out: a re-sync, a session that grew, a file that was moved, renamed, linked or re-timestamped, the same conversation id. A new sentence from that source that holds the wording as whole words is left out too. The source itself is not suppressed: the rest of it is captured as usual. How a source is recognised depends on what it carries, read from the code: (1) **an id that travels with a copy**: a Claude Code session file is the session named by the `sessionId` inside it (a sub-agent file carrying its parent's `sessionId` is that session, and a renamed, moved or re-saved copy is the same session); a Codex rollout by the `id` in its `session_meta` line (the unit id stays the file name, so no unit changes; the id is kept as one more key of the unit, and a renamed or moved rollout is the same source); a ChatGPT, Claude.ai or OpenAI conversation by the conversation id in the export; a Readwise highlight by its id. (2) **real path and inode**: watched files, Obsidian vault sections and skills (a symlink, a hard link, the same file moved and a case change are the same file; a path that does not exist, or is some other file, proves nothing). **A capture that does not have that identity lands as written**: Revien does not guess from content that it is a copy, so a copy of the source under a different identity (another id, another path) is not recognised, and the response says so ("a copy of this source under a different identity (another id, another path) is not recognised; use --everywhere to keep this wording out of every source"). A source with no identity of its own (MCP, Hermes, Ollama, LangChain, API feeds, `revien ingest`) cannot be bound, and the response says so (`not_bound`). Fragments under 20 characters are kept out of their own source by its identity only (response `fallback`). The decision is made inside a write transaction taken with BEGIN IMMEDIATE by the pipeline's keyed-refresh path, graph import, the OpenAI adapter, skills, vault reconcile and skill proposals; the pipeline's append path writes and then undoes what was forgotten inside one IMMEDIATE transaction (`enforce_after_write`). Forget itself commits its denylist under BEGIN IMMEDIATE first and plans the removal after that commit. On an upgraded database a forget of an unproven node binds to the source its own source key names (session id, conversation id, highlight id, vault section) when it is known; when no identity is known the response says so (`identity_note`).
- **Matching is by whole words.** The wording is matched case-insensitively on word boundaries, Unicode-aware, and only the sentence that holds it is cut: forgetting the entity "API" does not touch "rapid" or "capital". The same matching is used for the audit, usage, receipt, candidate and `training.db` scrubs, which are limited to rows that carry the forgotten wording or one of the words only the forgotten text had.
- **Another unit's nodes are left alone.** A forget does not rewrite a node whose owner is not proven, another unit's context node, a hand-added node or another unit's audit history; unproven nodes are kept and listed (`unproven`). A node is listed in one place only.
- **Plain forget is per source; `--everywhere` is explicit and exact.** A plain forget reaches the source it was forgotten from. Other sources that hold the wording are untouched, and the response names each one (`still_held_by`). `revien forget --everywhere` (`everywhere` in `POST /v1/nodes/{id}/forget` and its preview) cuts only the exact wording that was targeted, the forgotten node's own wording, out of every other node that holds it, in every source, in place: the sentence goes and the node stays (a node that was only that sentence stays as `[removed]`, and so does a label that was a piece of it). Apart from the node you named, nothing is deleted because of it, and no node of another source is cut back to its label; a node written by several sources keeps all of its owners and has no single origin, so the response says so (`identity_note`). Every node whose wording was cut is listed with its source in `cut_in_place` (the origin's own conversation too, marked `origin`), and the message is built from what happened. The wording is kept out of every source from then on: any sentence of any capture that holds it is left out, and a capture that is exactly that wording is refused. `revien restore forget:<id>` lifts such a record (`revien restore --list` shows it). Every response carries `reentry`: the scope that applied, what it stops coming back and what it does not. There is no MCP forget surface.
- **`revien watch` snapshots are scrubbed.** Plain and gzip snapshots of the database get the same treatment as the live database (removed nodes, their vectors, cut text, the queries and receipts of the recalls that surfaced them); a snapshot, or part of one, that could not be scrubbed is named.
- **Every capture path is gated.** A refused capture writes nothing: REST ingest answers `suppressed: true` with `suppression_note`, MCP `revien_store` and the Hermes store tool return the same two keys, `revien ingest` prints "Not ingested", the scheduler reports `items_suppressed`, and the importer report counts `units_suppressed` (only a capture that is exactly wording banned by `--everywhere` is refused whole). Sentences that were forgotten are left out of the capture that is written. Graph import (`revien import`, `POST /v1/graph/import`) skips such nodes and their edges (`skipped_suppressed`) and leaves the sentences out of the context records it imports.
- **Restore.** `revien restore PATH` lifts the forget records bound to that one file; `revien restore UNIT_ID` those bound to that unit; `revien restore forget:ID` one record. A bare name that matches more than one is refused with the candidates listed. `revien restore 'projA/**'` lifts several: it lists them first and asks (or takes `--yes`); a pattern of only wildcards is refused. `revien restore --list` shows what is active. Every lift writes a `restore` audit entry. `revien import-chatgpt`, `import-claude` and `import-readwise` take `--override-suppressed` to import units a `--everywhere` ban refused anyway (the record is lifted and audited). No REST or MCP route can lift a record. A restore lets the wording be captured again; it does not bring a removed node back.
- **Fencing and old daemons.** `revien sync reset` needs `--yes` once the database holds an explicit forget. `revien forget` refuses ("Restart required") while a daemon without the forget gate answers `/v1/health` on loopback or has a live heartbeat in the database; `POST /v1/nodes/{id}/forget` answers 409 `restart_required` when another daemon serving the database lacks the `forget_suppression` feature. A capture asks the gate again just before it writes and a forget takes the same lock, so inside one process a sync that fetched a unit before a forget cannot write it back.

### Changed by the forget work
- **Forget no longer follows a conversation.** `forget_node(cascade=True)` and `--cascade` are removed; forgetting a context node is refused (above). A forget names the node, and acts on the nodes of that source that carry its wording. Children of a removed node still point at a content-free tombstone marker; the marker no longer stores the caller's `reason`.
- **`retention=expire` writes `delete`, not `forget`.** `POST /v1/retention/sweep` is the delete verb; the previous `forget` audit entry with `reason: retention_expire` is gone.
- **`GET /v1/nodes/{id}/forget/preview` returns the forget plan** (`would_remove`, `would_cut_back`, `would_keep`, `unproven`, `would_cut_in_place`, `bound_to`, `not_bound`, `reentry`), or the refusal for a context node, instead of the `DERIVED_FROM` subtree, and takes `everywhere`.
- **Deleting a node now also removes its ownership rows, supersession candidates and distill manifest rows.**
- **Session units.** The Claude Code adapter adds `session_id` (the `sessionId` in the file) to each item's metadata, so a sub-agent file that carries its parent's `sessionId` belongs to the parent's unit; the Obsidian adapter adds `path` to each chunk's metadata; OpenAI message nodes carry `verbatim: true`, and a message is one specific thing: it can be forgotten.
- **A LangChain `save_context` is one capture.** Its question and answer share one `capture_id`, so forgetting either covers both.

### Fixed
- **A forget no longer crashes with `database is locked`** when a capture holds the write lock: it keeps trying for up to 25 seconds, then answers `busy` (HTTP 503) and says whether the forgotten wording had already been kept out of new captures; the retrain note now says the real reason the retrain did not run (the exception, or how many signals are left).
- **Cutting a sentence no longer takes the next one with it** when the wording ended exactly at its full stop.
- **A keyed refresh no longer fails with a foreign key error** when a forget or delete from another connection removes its context node while it is waiting: the refresh takes the write lock first, captures the text as new if the record is gone, and the scheduler retries an item once on such an error instead of aborting the adapter's sync.
- **Graph import no longer drops a context node because its label equals a forgotten label,** and with it the node's other sentences.
- **A database from before the confidence layer (v0.2.x-shaped) could not be opened** (`no such column: confidence`), on v0.3.0 and on main: two indexes were created before the columns they index. They are now created after the migration that adds the columns.
- **A long run of capitalised words no longer crashes ingest or recall.** The rule extractor took an unbroken run of capitalised words as one entity, so an attendee list ("Attendees: Dana Reyes Marco Bell Priya Shah Tomas Lind ...", 275 characters) made a label over the 200-character limit: `revien ingest`, REST ingest and MCP `revien_store` failed and the memory was not saved, and `POST /v1/recall` answered 500 from about 220 characters of query. A candidate entity longer than the 200 characters a label holds is now not an entity at all, rather than cut down into a shorter, wrong name; up to 200 characters, entities are extracted exactly as before, and the rest of the text is extracted and saved as usual. The same bound holds for "the <word> tier/layer/service" phrases. A topic made from a very long word, and a declared link (a vault note title, a `[[link]]`, a Readwise book title) over 200 characters, are cut at 200 like other labels taken from text; a link keeps its whole text in the entity's content, and a forget of that entity uses the whole text, so it is found word for word and cut from every note that linked it (the cut is marked in the entity's metadata, `label_cut_from_len`; an entity without the mark is its label, as before, and an edit of the content drops the mark). Entity extraction is unchanged on the repository's fixtures, docs and test strings (20,152 texts) and on 734 paragraphs of installed package docs; only text that crashed before extracts differently.
- **A node that does not fit the schema is a 422, not a 500.** REST answers 422 with `reason: schema_limit` and the field and kind of problem (`label`, `string_too_long`), and repeats nothing that was sent. Before, recall and `PUT /v1/nodes/{id}` with a label over 200 characters answered 500, and ingest quoted part of the text in a 400.

### Known limits of the forget work
- `--wording` matches the exact characters: a different case, or the same secret base64- or URL-encoded, is a different string, and each form must be named. Its length is recorded (a keyed hash of the string itself is not reversible).
- A copy of a secret that was sent to a cloud extractor, a provider or a backup before the forget cannot be recalled by any forget: rotate first.
- If `forget.key` is lost, earlier records no longer keep their wording out of new captures. Every capture, the daemon start and `/v1/health` say so, and the earlier ones have to be forgotten again; their entries cannot be rebuilt without the key. A key wrapped over lines shorter than 20 characters is not recognised as one string, and a string that happens to match across a break after a line of 20 or more characters is cut across it.
- **"Gone everywhere" means exactly this** for `forget --wording`: the whole string and every reportable piece of it (a prefix at the end or a suffix at the start of a text, 8 characters or more) are absent from every text column of the live database (read from the schema, `revien/forget/inventory.py`: nodes, edges, audit rows, identity columns, `capture_units`, `node_provenance`, `sync_cursors`, the manifest, candidates, judgments, receipts), from the database file, its write-ahead log and shared-memory file (the string, wrapped or not, and 16-character pieces), and from every `revien watch` snapshot (plain and gzip, by column and by raw bytes). Anything else is a leftover and the answer is "forgotten from Revien". A column the schema gains is included until a person classifies it (`tests/test_forget_inventory.py`).
- **Identities are renamed, not left.** A key inside `source_id`, `origin_source`, `session_key`, `project_key` or a unit id is cut out of every place that identity is stored (nodes, `node_provenance`, `capture_units`, suppression keys, snapshots) with the same cut, and a later capture whose source carries the key is cut the same way, so the unit keeps one name. The answer lists what was renamed (`renamed`, `renamed_ids`; ids only, never the key). If the cut form is already taken by another record the row is left, named as `identity_unrenamed`, and the answer is not "gone everywhere".
- **Truncated labels.** A label, preview or context line that is a verbatim stretch of the node's content and stops inside the cut occurrence (also followed by `...` or an ellipsis) is cut with it, in the node, its audit rows (also of deleted nodes), its metadata and the snapshots; a fact taken from the same capture is cut the same way. At capture, a label derived from content that holds a named string is cut at the store, so no writer (adapter, skills, importers, vault) can land the piece.
- **A derived stretch is cut only when it is unambiguous.** A label, preview or fact taken from the same capture is cut only if every place its text stands in the captured text (the node itself and the capture's context records) is a cut occurrence. If the same words also stand alone ("reset the password." beside "reset the password123456"), it is reported as `partial_copy` and left. Other derived facts are not evidence of ambiguity (they share the sentence).
- **Evidence for "unambiguous" comes from every unit that vouches for the record**, not only the unit the string was cut from: a decision two sessions share is judged against the captured text of both, case-insensitively. Where the words also stand alone in any of them it is reported, not cut.
- The record's own words count as evidence too: its content as it was before any cut and its other text fields. A stretch that also stands alone there ("rotate the staging-credentials monthly.") is reported, not cut, even when the other session's record is gone. A copy that runs to the very edge the field was cut at is treated as another truncation only if the record's create audit row names the capture (`capture:<unit>`) whose captured text holds the occurrence; a record made any other way (hand-added, imported, deduped into from another session) or whose create row is gone is reported, never cut on a guess.
- **Every writer of an identity or free text re-cuts a named string**: node and edge writes, `update_node` (`source_id`, `confidence_set_by`), receipts (`runtime`), `store_meta`, `sync_cursors` (`adapter_name`, cut inside the write transaction), judgments (`episode_key`, also when looked up), `update_edge`, the vault manifest (`note_stem`, `section`) and `lifted_by`. A rename that would put `nodes.source_id` or a unit onto another source's name is not made. A column of any type that can hold text (SQLite affinity: everything except INTEGER and REAL) is in the inventory. A rename that would merge two units is not made; it is listed as `identity_unrenamed`.
- **Raw-byte pieces (16 characters) can match ordinary text that shares a prefix with the string; the answer then names a piece, never the string, and stays off "gone everywhere".
- The piece report (`partial_copy`) checks only the start and end of each text: a fragment in the middle of a field is not reported. It can also be conservative: a prefix shared with ordinary text (`password`, a webhook or URL prefix) holds back "gone everywhere" until you read the report. It scans every node field, audit row, edge, candidate, judgment, receipt and watch snapshot; Revien's own actor strings are left out, and a snapshot that cannot be read is listed. Measured cost: one forget took 66 to 106 s (noisy) on a 127 MB database with 50,000 nodes and 200,000 audit rows, and captures kept working during it. The compiled pattern is now cached and non-JSON cells skip the decode attempt (a 12,000-node synthetic database: 7.9 s before, 5.1 s after); the 127 MB figure was not re-measured.
- A hard link to a file that replaced the forgotten one at its path is a different file by inode and lands as written (a plain path or a link to the original is still kept out); this follows the identity rules above, and `forget --everywhere` keeps the wording out regardless.
- A node that other captures vouch for keeps its label after a plain forget: forget is per source, so the name stays for the sources that vouched for it, the response discloses it (`still_held_by`, `other_units`, and "Forgotten from Revien" instead of "Gone everywhere"), and `--everywhere` removes it.
- A forget keeps wording out of the source it was forgotten from, by that source's identity. A copy of the source under a different identity (another id, another path, no id at all) is not recognised and lands as written; `forget --everywhere` keeps the wording out of every source. The response says this each time.
- Wording is recognised as whole words, case-insensitively and with the same punctuation inside it; a paraphrase ("the CFO" for a name) is not the wording. A sentence that said it without a node being made of it cannot be named, so it stays until it is forgotten through a node that holds the same wording.
- A sentence shorter than 20 characters is kept out only of the source it was forgotten from, by identity; with `--everywhere` the wording itself is still matched in every source.
- Shared channels cannot be bound (they have no stable item identity), and a graph file carries no record of who wrote a node: a node imported from one is bound to the source its own source key names when it names one, and to nothing otherwise.
- A forget run from the CLI and a capture in a daemon take turns on SQLite's write lock: the forget commits its denylist first and plans the removal after it, a capture decides after it holds the lock, and the pipeline's append path undoes inside one IMMEDIATE transaction what a forget made forbidden while it ran. A reader can see a forgotten sentence for the length of that one write; nothing is left once both have finished.
- `training.db` rows are scrubbed; trained model files under `~/.revien/models` are not rewritten and cannot unlearn (stale until retrained; the response names them). If another connection holds the database, the write-ahead log may not truncate; the response `storage` says so.
- The v0.2.x database is a hand-built schema: the repository history starts at 0.3.0, so no 0.2.x code exists to make a real one.


### Changed (read this: some memories lose their date)
- **Existing memories from Claude Code, Codex, every Obsidian note (the upgrade backfill cannot tell a frontmatter date from a file date, so all `obsidian` rows are labeled `mtime`), and the file watcher will no longer show a date.** Their stored `recorded_at` was a file modification time (when a file was last written), not when anything was said, so showing it as "when said" was false. They keep their `recorded_at` for ordering but are labeled `mtime` (or `unlabeled`/`undated` when no source can be derived) and render with no date and no date note. Nothing is deleted. Re-ingest does NOT restore a date for an unchanged keyed session (the keyed re-ingest is a no-op), and `sync-vault --full` adds a second context node beside the old one rather than relabeling it; a true date comes only from newly ingested content.
- **Session adapters (Claude Code, Codex) now stamp the first message's time, not the file mtime**, labeled `content` (`mtime` only when no message carries a time). Obsidian notes carry `content` only when the note has a frontmatter date, otherwise `mtime`.
- **Hermes and MCP `store` capture now stamp the capture time** (labeled `capture`) instead of leaving `recorded_at` empty. This changes recency scoring for those rows: they now rank as recent-as-of-capture instead of undated.
- **`recorded_at` on the API means "when it was said" only when `recorded_at_source` is `content`, `capture` or `import`.** For `mtime`, unlabeled, or null, treat it as unknown; consumers that render a date should gate on the source (`revien.dates.said_date`).
- **Every ingest path now declares an honest `timestamp_source`:** `sync-vault` passes the adapter's source through (a note without a frontmatter date is `mtime`), `revien ingest` and MCP stamp the capture time as `capture`, `POST /v1/ingest` accepts `timestamp_source` (a request that supplies its own `timestamp` and no source is `content`; with no timestamp at all nothing is stamped), importers are `content`, reconcile claims, skill ingest and skill proposals are `capture`.
- **Distilled vault notes no longer print a date for mtime or unlabeled memories** (the provenance line previously rendered `recorded_at` unconditionally).
- **`revien status` splits the old `unknown` bucket** into `undated` (no `recorded_at`) and `unlabeled` (`recorded_at` set, no source), and marks `mtime`/`unlabeled`/`undated` as `(date not shown)`.
- **Successor lookup on edit/delete runs only under `REVIEN_EMBED_CONTEXT=prev`**, and the previous/next-turn lookup now range-scans `idx_nodes_session (session_key, recorded_at, created_at)` (older databases drop and recreate the narrower index automatically on open).

### Added
- **`onnxruntime.disable_telemetry_events()` runs before any model loads (the Windows ETW path); the sovereignty report records `ort_telemetry_disabled`.** On its own this does not stop the telemetry of onnxruntime 1.29.0 and later on Linux and macOS: see "Fixed (read this: ONNX Runtime 1.29+ sent telemetry to Microsoft)" above. OS-level diagnostic upload of events ONNX Runtime already emitted on Windows is outside Revien's control.
- **Pre-existing rows are labeled with `recorded_at_source`; an unknown or mtime date is never shown as "when said".** A `user_version` 4 backfill (and standalone migration 004) derives the source from each row's origin; `said_date()` renders a date and the note only for content/capture/import, so unlabeled and mtime rows are undated; `revien status` counts nodes by source.
- **Recall results carry `recorded_at`.** Every recall result now has `recorded_at` (when the memory was said, ISO-8601 in the speaker's own UTC offset, or null when unknown) across the daemon, MCP, CLI and TOON; memory-context blocks show each memory's date as `[YYYY-MM-DD]` so a consuming model can resolve "yesterday" or "next month".
- **No relative age is shown to a reader or model.** Memory blocks show the absolute `[YYYY-MM-DD]` date of when a memory was said (`recorded_at`), never an age computed from ingest time (`created_at`); the date is omitted when unknown, and the Ollama memory-context line now shows it instead of a misleading "N days ago".
- **TOON recall gains `recorded_at` and `recorded_at_source` columns.** The tabular recall rows carry when each memory was said and where that time came from; `parse_recall` tolerates TOON from an older daemon that has neither column.
- **`REVIEN_EMBED_CONTEXT=prev` (opt-in).** Embeds each conversation turn together with the turn before it in the same session; the recipe is recorded in the store and a mismatch at open warns in `status()` and the recall `semantic_note`, not only on stderr. Editing or deleting a turn re-queues the next turn for embedding so forgotten text cannot stay findable through its successor's vector. New index `idx_nodes_session` backs the previous/next-turn lookup (created automatically on open).
- **The embedder is recorded in the store.** `semantic_meta` keeps `embed_model` and `embed_dim`. Opening with a different model warns (`revien reindex`); a dimension change degrades recall to graph-only with a clear note instead of failing silently, and `revien reindex` now recovers by rebuilding the vector table under the new dimension. `reindex` records the new recipe only when every batch succeeded. While it runs the store holds `embed_state=rebuilding` (the intended model/dim under separate keys); a failure part-way leaves `embed_state=partial`, a warning in `status()["warnings"]` and the recall `semantic_note` on every open until a full reindex succeeds, a loud stderr line, and `revien reindex` exits non-zero.
- **Readers are told what the bracketed date means.** The benchmark answerer prompt gains one rule (the bracketed date is when a memory was said; resolve "yesterday"/"last week"/"next month" against it) and the Hermes, Ollama and LangChain memory blocks carry a one-line note to the same effect when any memory is dated; `READER_CONTEXT` is now `dated-resolved`.
- **Importers — `revien import-chatgpt` / `import-claude` / `import-readwise`.**
  Batch-import a ChatGPT export, a Claude.ai export, or a Readwise
  highlights CSV through the same ingestion pipeline every live adapter
  uses (`revien/importers/`): deny list, context fence, dedup, and
  idempotent `ingest_key` refresh all apply, so re-running an unchanged
  export is a no-op. ChatGPT and Claude each become one unit per
  conversation; for ChatGPT the unit is the thread actually displayed
  (`current_node`'s parent chain back to root) — a message on an edited-
  away branch is never ingested. Readwise becomes one unit per highlight,
  linked to its book via a declared entity edge. Every command accepts
  `--dry-run` (parses and reports counts, writes nothing) and `--limit N`.
  Origin fields are stamped `chatgpt` / `claude` / `readwise` with
  `origin_source="import"`. Zero new dependencies — stdlib `zipfile`/
  `csv`/`json` only, and an export .zip is read straight out of the
  archive, never extracted to disk.
  - Known limits: (a) re-importing an EDITED conversation refreshes the
    verbatim text and adds new claims but does not retract claims extracted
    from the old text — the pipeline's keyed refresh is add-only; (b) an
    unclosed recall-marker (e.g. a truncated export, or a conversation that
    itself quotes Revien's memory-context marker) makes the context fence
    drop the whole remainder of that conversation's import unit from the
    marker line onward, not just the turn the marker appears in.
- **Benchmark: end-to-end LoCoMo LLM-judge track.** `revien_bench/judges.py` —
  a SEPARATE, never-blended binary CORRECT/WRONG accuracy score from an LLM
  comparing each predicted answer to the LoCoMo gold answer, alongside (not
  instead of) the official token-F1 metric. `runner.py --judge {f1|ollama:<m>|
  openai:<m>|openrouter:<m>|together:<m>|claude:<m>}` (default `f1` = no LLM
  judge, report shape unchanged). Mirrors the LLM-reader track's transport,
  once-to-stderr cloud disclosure, cost-ESTIMATE table, and frozen/sha256-gated
  prompt (`prompts/judge.txt`) exactly — same env vars, same egress honesty.
  `sovereignty.network_egress_zero` now judges the `--judge` spec the same way
  it already judged `--answerer`: a cloud judge FAILS and is named, even at 0
  measured calls; `ollama:<model>` is loopback-local and PASSes. Report gains
  `judge` (spec, model, prompt sha256, overall + per-category accuracy, judge
  errors, network_calls, cost_usd) and `reader` blocks, and `report.py` renders
  them as a separate "End-to-end QA (LLM judge)" table explicitly labeled "not
  comparable to the retrieval metrics above." Per-question rows gain
  `judge_correct`/`judge_error`; older checkpoints without these keys resume
  fine (tolerated as absent, not corrupting the aggregate).
- **Origin layer — every node now carries where it came from.** Four
  nullable columns on `nodes` (`revien/graph/schema.py`): `origin_runtime`
  (claude-code/codex/hermes/ollama/openai/langchain/obsidian/file/api/
  chatgpt/claude/readwise/None), `origin_source` (live/import/vault/watch/
  api/None), `project_key`, `session_key`. A shared pure function,
  `revien/graph/origin.py:derive_origin(source_id)`, maps each adapter's
  `source_id` convention (`claude-code:{project}:{session}`,
  `codex:{project}:{session}`, `hermes`, `openai:conversation:{id}`,
  `vault:{path}#{slug}`, `file:{name}`, `api:{url}`, ...) to the four
  fields; unrecognized prefixes come back all-`None`. Every adapter now
  sets these explicitly on `IngestionInput`; `revien/ingestion/pipeline.py`
  stamps them on every produced node (including `context` nodes) in the
  same loop that already stamps `source_modality`/`recorded_at`, falling
  back to `derive_origin(source_id)` when a caller omits them.
  Migration `revien/graph/migrations/003_origin_layer.py` adds the columns
  and three indexes (`idx_nodes_origin_runtime`, `idx_nodes_origin_source`,
  `idx_nodes_project`) and backfills every existing row where
  `origin_runtime IS NULL AND source_id != ''` via the same
  `derive_origin`; idempotent — a second run backfills 0 rows.
  `export_graph`/`import_graph` round-trip all four fields.
  Honesty note, stated plainly because it changed the plan for this leg:
  the adapters' `"adapter"` tag on `IngestionInput.metadata` never reached
  a stored node — `pipeline.py` never reads `IngestionInput.metadata` at
  all (verified: zero references). Backfilling origin from that metadata
  was never possible; the migration and the pipeline fallback both derive
  origin from `source_id` instead, and an in-place guard in
  `store._ensure_db()` runs the same backfill for any database that skips
  the numbered-migration path.
- **`--source` filter on recall, status, the daemon, and TOON.**
  `store.list_nodes` gains `origin_runtime` (str or list) and
  `project_key` filters as a SQL prefilter (not a post-filter on the
  candidate set); the graph-walk's candidate fetch takes the same filter,
  closing a leak where a walk could pull in a node from a runtime the
  caller had just filtered out. `engine.recall(source=...)` filters
  candidates by `origin_runtime`; every `RetrievalResult` now carries
  `origin_runtime`, `origin_source`, `project_key` (`None` allowed, key
  always present so TOON's tabular reshape stays uniform across results).
  `POST /v1/recall` accepts `source` (str or list); `GET /v1/nodes` gains
  `origin_runtime` (repeatable) and `project_key` query params; the recall
  response's `results` and `toon.py`'s `serialize_recall`/`parse_recall`
  carry and round-trip the three fields. CLI: `revien recall --source
  claude-code` (repeatable), `revien recall` prints a runtime column,
  `revien status` prints a per-runtime node-count table.
- **`revien token` + file-backed pairing auth.** `revien/pairing.py`:
  `mint_token()` (32 bytes, `secrets.token_urlsafe`, written 0o600 where
  the OS honors it) at `$REVIEN_HOME/pairing.token` (default
  `~/.revien/pairing.token`); `configured_token()` resolves
  `REVIEN_CAPTURE_TOKEN` (env) first, then the file, then `None`. `revien
  token` prints the token, minting one if absent; `--rotate` mints a
  replacement; `--path` prints only the file path. The full token prints
  exactly once per invocation — never partial, never masked.
  `daemon/server.py`'s `check_capture_auth` now resolves the token through
  `pairing.configured_token()` instead of reading the env directly, so a
  remote caller can pair via the minted file with no env var set. A new
  `require_mutation_auth(client_host, auth_header)` — same rule, separate
  name — gates the skill-mutation endpoints below. Loopback stays trusted
  unconditionally; a remote caller with no token configured gets 403, a
  remote caller with the wrong token gets 401. `revien status` prints
  `pairing token: set (env)` / `set (file)` / `not set`.
- **`revien skills ingest` / `list` / `show`.** A new `NodeType.SKILL`
  node stores a `SKILL.md`'s body verbatim (frontmatter stripped) via a
  minimal non-YAML parser in the `obsidian.py` style
  (`revien/skills/frontmatter.py` — name/description/triggers/version,
  inline or block list; no pyyaml). `revien skills ingest [--path P]...
  [--global]` scans project skill folders (default `./.claude/skills`,
  `./.codex/skills`) or, with `--global`, the global homes
  (`~/.claude/skills`, `~/.codex/skills`, `~/.hermes/skills`) and is
  idempotent by path — re-ingesting an unchanged skill refreshes its node
  in place rather than duplicating it. `origin_runtime` is set from which
  root a skill was found under (`.claude` → claude-code, `.codex` → codex,
  `.hermes` → hermes, else `None`); `origin_source` is `vault`; a project
  skill's `project_key` is its containing project folder's name, a global
  skill's is `None`. `[[wikilink]]`s and trigger words in the body get
  best-effort `RELATED_TO` edges to existing `ENTITY`/`TOPIC` nodes by
  exact case-insensitive label match — no new entities are created.
  `revien skills list [--project P] [--status S] [--format json|toon]` and
  `revien skills show <name>` (prints the body). A user-authored skill is
  `origin=user`, `curated=True`, and sorts before any engine-origin skill
  of the same name everywhere skills are listed or recalled.
- **Skill proposals — the engine drafts a skill from what you actually
  did.** `revien/skills/proposals.py:detect_repeated_sequences` groups
  live `ACTION` nodes by `(project_key, session_key)` (or, when
  `session_key` is `None`, by `(project_key, recorded_at date)` as a
  time-gap fallback), normalizes each label (lowercase, strip punctuation,
  drop leading articles/pronouns, collapse whitespace), and slides 2-4
  gram windows over the ordered sequence to find a step sequence that
  repeats. Detection thresholds are fixed for this release —
  **3 occurrences across at least 2 distinct sessions** — not adaptive;
  adaptive per-user thresholds are v0.5. A qualifying pattern becomes
  exactly one `SKILL` node (`propose_skills`, idempotent by
  `pattern_hash` = sha256 of the normalized steps): `metadata.origin =
  "engine"`, `status = "proposed"`, `confidence = 0.5`, `source_type =
  INFERRED`, with a `DERIVED_FROM` edge to every source `ACTION` node it
  was built from. When an LLM extractor is configured
  (`REVIEN_EXTRACTOR != rule-based`) the body is drafted through it and
  `draft = True`; the rule-based path sets `draft = False` and only ever
  writes a numbered-steps skeleton. A proposal is never created with
  `status = "active"` — a human has to move it there.
  `revien skills accept <node_id>` sets `status = "active"` (origin stays
  `engine`), `revien skills decline <node_id>` increments `declines`; the
  third decline soft-invalidates the node via
  `GraphOperations.invalidate_node`. Both audit before/after snapshots
  (`skill_accept` / `skill_decline`); both take exactly one node id, no
  `--all`. A same-name proposal never overwrites a user-authored skill —
  not because of the `curated` flag (no gate reads it for skills today;
  SKILL nodes never enter the ClaimGovernor's supersession candidates),
  but structurally: every proposal's label carries a "proposed: " prefix
  no hand-written skill would use, and dedup only ever compares same-type
  nodes. `GET /v1/skills` (filters: status, origin, project_key), `GET
  /v1/skills/{node_id}`, and the two mutating routes — `POST
  /v1/skills/{node_id}/accept` / `.../decline` — gated by
  `require_mutation_auth`. Recall's response gains `skill_proposals`
  (always present, may be `[]`): proposals with `status = "proposed"`,
  `draft = True`, not invalidated, whose normalized step labels share at
  least one keyword (length ≥ 4) with the query — a rule-drafted skeleton
  proposal (`draft = False`) never surfaces there, only in `revien skills
  list`. Same shape in JSON and TOON; TOON carries it as a separate
  top-level tabular array and `parse_recall` round-trips it, present as
  `[]` when empty.
- **BM25 lexical lane (REVIEN_LEXICAL=bm25) + entity-anchor union (P1
  follow-up)** — `revien/retrieval/bm25.py` is a production-validated
  overlay ported near-verbatim from a pre-0.3.0 engine where it measured
  recall@10 0.5814 -> 0.6395 (REVIEN_HYBRID=rrf, live graph): a pure-stdlib
  Okapi BM25 ranker over the same node label+content corpus the shipped
  substring keyword lane scans. Where that lane treats every keyword hit
  the same (a document repeating a common word looks as relevant as the
  one document holding the rare, query-specific term), BM25 scores term
  rarity (inverse document frequency) and saturating term frequency, so
  the genuinely distinctive document wins. `_lexical_candidates` dispatches
  both call sites that previously called `_keyword_search` directly — the
  RRF fusion list and the keyword-fallback anchor path — to whichever lane
  `REVIEN_LEXICAL` selects; unset (or anything but `bm25`) is the shipped
  keyword lane, byte-identical. BM25 scores compose with semantic
  similarity by MAX (not sum) at the same seam the overlay used, so a node
  with both signals isn't double-counted; `score_breakdown["bm25_score"]`
  only appears when the lane is actually selected, same pattern as
  `semantic_sim`.
  Also lands the P1 regression fix this lane's production deployment
  exposed: under `REVIEN_HYBRID=rrf`, entity anchors (`_find_anchors`,
  alias expansion included) used to be REPLACED wholesale by the RRF-fused
  keyword/semantic candidate list — measured +65 disconnected results on
  the eval, because any node reachable ONLY through an entity match (never
  surfacing in either fusion list) stopped seeding the walk at all. Entity
  anchors are now PREPENDED onto the fused set unconditionally under
  `REVIEN_HYBRID=rrf` (no separate flag — this corrects a known
  regression, not a new experiment), and because `_find_anchors` already
  runs its `REVIEN_ALIAS` one-hop `ALIAS_OF` expansion before this union,
  an alias-expanded anchor now survives into the RRF path exactly like it
  does on the shipped path. The prepend is a real ordering effect, not
  cosmetic: `diagnostics["anchors"]["all"]` now lists entity anchors
  (deduped, keeping first occurrence) ahead of the fused list, and — since
  the walker seeds every anchor at distance 0 with its own path entry —
  can change which anchor's label leads a shared result's `path` when a
  node is reachable from both an entity anchor and a fused one. Both
  defaults stay off: unset `REVIEN_LEXICAL` is the exact keyword lane;
  unset `REVIEN_HYBRID` is the exact shipped anchor path.
  Honesty notes from review: (1) this port caps the RRF path's lexical
  candidate list at `semantic_top_k`, where the production overlay this
  was validated against ran that list uncapped — the quoted recall@10
  0.5814 -> 0.6395 numbers come from a slightly different configuration;
  a LoCoMo cross-check of the capped shape is still pending, not done.
  (2) `_bm25_candidates` reintroduces the exact
  `list_nodes(limit=999999)`-then-scan-in-Python shape OPEN 2 (see
  `store.py`'s `search_nodes_keyword`) moved OFF of and into SQL, because
  BM25's document-frequency/average-length stats need the whole corpus's
  tokens, not a pre-filtered slice — measured ~2.2x recall latency at 4k
  nodes vs the keyword lane's SQL-side scan when `REVIEN_LEXICAL=bm25` is
  selected; unselected, the cost isn't paid. (3) `REVIEN_RRF_K` stays
  unvalidated by design — a malformed or non-positive value silently falls
  back to the default (60.0), matching every other env-float ranking knob
  in this class; it is never allowed to raise and crash `recall()`.
- **Evidence-backed alias resolution (alias leg)** — "Sam", "Sam R.", and
  "sam@..." land as three separate ENTITY nodes (extraction has no way to
  know they're one person), and a recall anchored to one of them used to
  never reach the others. A new `ALIAS_OF` edge type (`revien/graph/schema.py`)
  joins surface-form variants and conceptual synonyms without ever merging
  the underlying nodes — reversible, audited, evidence-only. `revien/alias.py`
  is the new inference pass: BLOCKED candidate generation (shared normalized
  token, or mutual top-K label-embedding neighbors — never all-pairs),
  precision-first scoring (name_form needs co-occurrence or embedding
  corroboration; conceptual needs BOTH high embedding similarity AND
  co-occurrence), hard guards against aliasing conflicting or
  differently-typed nodes, and idempotent re-runs. Opt-in via
  `revien dream --alias` / `Consolidator.run(alias=True)` / `POST
  /v1/consolidate {"alias": true}` — off by default because, unlike the
  other dream passes, it writes new edges. At recall, `_find_anchors`
  unions in each anchor's LIVE `ALIAS_OF` neighbors, one hop only (no
  transitive chaining — that compounds false-positive risk multiplicatively
  for a gap one hop already closes); gated by `REVIEN_ALIAS` (default on).
  `revien aliases` lists live alias pairs with their evidence;
  `revien aliases --remove <edge_id>` reverses one (soft-invalidate,
  audited, never deleted). `POST /v1/edges` also accepts `alias_of` directly
  for manually-declared aliases (routed through `add_edge_audited` too, so a
  manually-declared alias carries the same create-audit row an inferred one
  does). New audited edge-mutation path (`store.add_edge_audited`,
  `store.update_edge`, `GraphOperations.invalidate_edge`) backing all of
  this — the existing (unaudited) `store.add_edge` is unchanged for its
  other callers.
  Coherent semantics after adversarial review: the graph walk
  (`get_neighbors_bulk` / `get_neighbors_weighted_bulk`) now excludes
  soft-invalidated edges for every edge type, not just ALIAS_OF — an
  invalidated edge never routes a walk again, so `revien aliases --remove`
  actually kills that pair's connection everywhere, not just at the anchor
  step. `REVIEN_ALIAS=0` disables anchor-expansion (distance-0 seeding)
  only — a still-LIVE alias edge legitimately continues to route ordinary
  graph walks at whatever hop distance it sits. Community detection
  (`clustering.py`) excludes ALIAS_OF edges entirely (a recall-routing edge
  reshaping topic communities was never the intent) plus any invalidated
  edge. name_form scoring tightened: the SUBSET shape — one label's
  normalized token set a strict subset of the other's, at ANY token count
  ("sam" is a subset of "sam r", but just as much "new york" of "new york
  times" or "ford" of "ford foundation") — can no longer be aliased on
  co-occurrence alone regardless of how much of it exists, because a
  qualified superset is usually a DIFFERENT entity that merely shares the
  shorter name (a first pass only caught the single-token case, missing
  "New York" / "New York Times"-shaped false positives — fixed to cover
  every token count). Only a real label-embedding similarity draws that
  shape now; every other name_form pair's co-occurrence bar rose from >=1
  to >=2 distinct shared neighbors, matching conceptual's bar.
- `action` node type — committed future work (to-dos, follow-ups, "I'll X"), DECISION's forward-looking sibling. Extracted by both the rule extractor (conservative commitment patterns) and the LLM extractor, and distilled to an "Actions" section in vault notes.
- **Persistent adapter-sync cursors** (`sync_cursors` table). The first-ever sync of an
  adapter starts at epoch, so everything from before the daemon existed is ingested; a
  daemon restart resumes from the last successful sync instead of resetting to now()
  and silently skipping the offline window. The cursor is captured BEFORE the fetch and
  persisted only on success — content landing mid-sync is caught by the next window,
  and a failed sync never advances the position.
- **`ingest_key` on `IngestionInput`** — stable re-ingest identity for a unit that is
  re-fetched whole on every change. The claude_code and codex adapters key each session
  file: a grown session now REFRESHES its one existing context node (no-op when
  unchanged, in-place update + re-extraction + dedup when grown) instead of stacking a
  duplicate whole-session context node every sync. No key = append behavior, unchanged.
  Note: refresh only ever adds — it never removes claims extracted from text that was
  later edited away; the key is intended for append-only units like session logs.
- **Context fence (leg 6c)** — recall re-entry no longer becomes new memory. Every
  ingestion route eventually calls `pipeline.ingest()`, and several of them inject
  Revien's own recalled memory back into the text they then hand to that same
  pipeline: Claude Code's harness-wrapped `<system-reminder>` blocks, ollama_adapter's
  `[Revien Memory Context]` fence, hermes_provider's `## Relevant memory (Revien)`
  header, langchain_adapter's `## Relevant Context (from N nodes)` block. Left alone,
  the graph re-learns what it already told you, with confidence compounding on each
  loop. `revien/ingestion/fence.py` strips exactly those marker-bounded spans —
  case-sensitive, pairing-based, no JSON/schema sniffing — before the ingest_key hash
  and before extraction. `REVIEN_FENCE` is ON by default (`REVIEN_FENCE=0` restores
  pre-fence behavior byte-identically); stripped spans are logged with source_id,
  count, chars, and which marker families fired, and content that fences down to
  nothing is skipped rather than stored as an empty husk.
- **Usage signal (N1) — did an answer actually draw on what recall handed it?**
  `mark_used` existed (access count +1, an "access" audit row, +0.05 on the
  node's edges) but its only caller was `POST /v1/mark_used`: the MCP server
  exposes only `revien_recall` and `revien_store`, nothing produced the signal,
  and the frequency term counted dedup hits instead of use. New
  `revien/usage/` closes that loop for Claude Code. `episodes.py` reads each
  session transcript for `revien_recall` calls (bare or
  `mcp__<server>__revien_recall`), the memories each returned, and the
  assistant's answer that followed. An episode is emitted only once its turn has
  closed (`stop_reason: "end_turn"`, or a new human prompt), so an answer still
  being written is never judged. Thinking blocks, tool inputs, `isMeta` and
  sidechain entries are never part of the answer. `evidence.py` gathers two
  independent signals per memory: shared distinctive terms, with the prompt's
  and query's own words removed first so restating the question proves
  nothing; and the best cosine between the memory and any answer paragraph,
  from the configured embedder (local by default), or `None` when the
  semantic layer is off. `judge.py:judge_use` is the rule: both signals must
  agree, it abstains when one is missing or when the memory has no distinctive
  words, and it is precision-first because a false "used" compounds. The
  starting bars are at least 2 shared terms (or every term of a one- or
  two-word memory) and similarity >= 0.75; they are constants meant to be
  tuned from shadow-mode data. Judgments land in a new `use_judgments` ledger,
  one row per (episode, memory), claimed by `INSERT OR IGNORE`. That makes
  rescans of a grown session no-ops, and two processes can never count one use
  twice; abstentions are not written. `shared_terms` holds the memory's own
  words, so every path that removes nodes takes their rows with it:
  `delete_node` (and with it forget, retention expiry, `DELETE /v1/nodes` and
  the scoped LangChain clear) and a `replace` import. The observer also skips any
  recalled memory whose node no longer exists, so a rescan can't copy
  forgotten words back in from the transcript. `REVIEN_USAGE` picks the mode:
  - `shadow` (default) records judgments only;
  - `apply` also calls `mark_used`: a judgment is recorded unapplied and
    marked applied only after `mark_used` succeeds. If it fails, the next
    pass or retry applies that used-but-unapplied judgment exactly once
    (concurrent retries cannot both apply it; a process that dies mid-apply
    leaves it unretried rather than risk applying twice, and `revien usage
    list` and the counts show it as "apply unknown", a separate bucket from
    applied);
  - `off` disables the pass.
  Unrecognized values fall back to shadow, so a typo never writes to the graph.
  `revien usage scan [--mode] [--full] [--path]` runs a pass with its own
  cursor (`usage:claude-code` in `sync_cursors`), and `revien usage list
  [--filter used|unused]` shows each judgment with its evidence. The daemon
  schedules the pass only when `REVIEN_USAGE_INTERVAL_HOURS` is set (opt-in,
  like dream mode). New `SemanticIndex.embed_texts()` embeds arbitrary text
  without touching the vector table.
- **Usage receipts: the same judgment for any runtime, not only Claude
  Code.**
  - `POST /v1/recall` with `"receipt": true` (and an optional `"runtime"`
    name) returns a `recall_id` plus `receipt_expires_at`. The default
    response is unchanged.
  - The client hands the answer back to `POST /v1/usage/observe {recall_id,
    answer, prompt?}`. That call returns, for every memory on the receipt,
    its verdict (used / unused / abstain), shared terms, similarity, the
    rule's reason, and whether it was applied. Errors: 404 unknown receipt,
    409 already redeemed, 410 expired, 400 empty answer. No judgment is
    written on an error (the expiry pass runs first, so such a call can still
    flag other overdue receipts).
  - A recall that returns no results gets no receipt (nothing could have been
    used), and neither does any receipted recall while `REVIEN_USAGE=off`
    (nothing would judge it): `recall_id` and `receipt_expires_at` are `null`
    and `receipt_note` says which.
  - With `REVIEN_USAGE=off`, `POST /v1/usage/observe` judges and records
    nothing; it closes the receipt (status `closed_off`, so it does not
    expire into a flag) and answers `status: "signal_off"` with a note. A
    second call gets 409 (`already_closed`).
  - A receipt's row is in the new `recall_receipts` table. It holds ids, the
    runtime and the query (so restated words can be discounted), never memory
    content. Memories are judged as they are now, not as they were recalled, and
    against exactly the text recall returned (a SKILL's index row, never its
    hidden body).
  - A receipt not redeemed within 24 hours becomes a flag. Flags are never
    deleted: `revien status` shows a count, `revien usage flags` lists them
    and `--dismiss` marks one as seen, and `GET /v1/usage/flags` returns
    them. A judgment that fails leaves its receipt open, so it expires into a
    flag rather than vanishing. Removing a node removes its id from receipts
    and flags.
  - Issuing a receipt and calling the usage endpoints take the same
    pairing-token gate as other writes (a remote caller needs the token;
    loopback is never gated); plain recall stays ungated.
  - The Hermes provider issues a receipt at `prefetch` and redeems it with
    the reply in `sync_turn`, on the existing worker, so turns stay
    non-blocking. The Ollama adapter does the same inside `chat()`. Both run
    only when `REVIEN_USAGE` is explicitly `shadow` or `apply`; unset, they
    issue nothing.
  - Not covered yet: Codex sessions (whose real format needs verifying against
    a live session first), receipts on the MCP `revien_recall` tool (Claude
    Code is covered by its transcripts), and the activation-level probe
    (tier 2, local open-weight models).
- **`revien sync reset <adapter>` re-reads an adapter's full history.** It
  clears the adapter's saved sync position so the next sync (default every 6
  hours) starts from the beginning. Only adapters that tag every item with a
  stable key (`claude-code`, `codex`) can be reset: their sessions are
  refreshed in place, not duplicated, so a reset is safe to repeat and
  nothing is deleted. Other adapters would add everything again as new nodes
  and are refused, as is the usage observer's `usage:` position (use `revien
  usage scan --full`). The command refuses without touching anything when the
  path is not a Revien database (a directory, an empty or non-SQLite file, a
  SQLite file whose `nodes`, `edges` or `audit_log` tables lack Revien's
  columns), checked on a read-only handle that creates no file; a database
  error is one clean line, not a traceback. Name and type are validated from
  the config before the database is opened, so a mistyped name does not
  migrate it.
  - `--orphaned` resets a saved position whose adapter is no longer in your
    config (its type cannot be checked, so it is allowed only when a saved
    position exists).
  - Reset/sync fencing: a reset keeps the `sync_cursors` row, blanks its
    position and bumps its new `generation`. The scheduler reads the
    generation before it fetches and saves its position only with a
    compare-and-set on it, so a sync that was running when you reset cannot
    write its older position back (the sync reports `reset_during_sync`).
  - Old-daemon detection: that protection exists only in a daemon built with
    it. A daemon from before it would write its old position back, and cannot
    read the blank position a reset leaves. So the reset is refused with
    "Restart required" (and "Nothing was changed.") while one may be running.
    A current daemon writes a heartbeat (features, pid, time) into the
    database's new `store_meta` table, refreshed every 10 s and removed on a
    clean exit (a row older than 60 s is ignored), and `GET /v1/health` now
    lists `features`; it adds no path and no id derived from one. A daemon
    from before reports no features: the command makes at most ONE health
    request, to a loopback address (`--daemon-url`, default
    `http://127.0.0.1:7437`), in `revien/loopback_probe.py`, and an answer
    without the features list refuses. Nothing answering means no daemon, and
    the reset proceeds. Only an IP literal in 127.0.0.0/8, `[::1]`, or the
    literal `localhost` (mapped to 127.0.0.1 by the probe itself) is
    accepted; any other `--daemon-url` (another IP, any other host name, a
    non-http scheme, a port that is not 1-65535) refuses the reset with "Use a loopback --daemon-url" and
    nothing is resolved or contacted, so no name leaves the machine. The probe
    never follows a redirect, never reads proxy settings, and returns only the
    features list and version. Limit: an old daemon on another port is found only if
    you point `--daemon-url` at it; an old daemon whose answer cannot say
    which database it serves refuses either way.
  - The egress gate (`scripts/gates/check_egress.py`) pins the SHA-256 of
    `revien/loopback_probe.py` and fails if any other file imports it other
    than as `from revien.loopback_probe import probe_daemon` used as a call,
    or reaches into it (alias, attribute, `__globals__`, `setattr`, a string
    naming it). The gate parses every file and flags those forms, which catches
    re-exporting its network module or patching it through the shapes it
    knows (it is a heuristic: for example a module name assembled at run time
    is not seen). It also flags `pkgutil.resolve_name` and `builtins.__dict__`
    use as dynamic imports; importing by file location or loader (`importlib.util`,
    `importlib.machinery` loaders, a module's `__loader__`), `runpy`, and
    reaching `import_module` through `operator.attrgetter` are known not to
    be caught and are listed as limits. The gate's self-tests cover both; its limits are listed
    when it runs.
- **Schema: migration 005 (`PRAGMA user_version` 5).** All of the above
  creates its tables in one numbered migration,
  `revien/graph/migrations/005_usage_layer.py` (the work lives in
  `GraphStore._migrate_add_usage_layer`, as for 003 and 004): `use_judgments`
  and `recall_receipts` with their indexes, `store_meta`, and
  `sync_cursors.generation` (existing cursors get generation 0; no existing
  row is rewritten). It runs on every connect until the marker is 5 and the
  schema is really complete, is idempotent, and upgrades databases created by
  main, by v0.3.0 and by the v0.3.0 commit; it can be run standalone with
  `python -m revien.graph.migrations.005_usage_layer [db]`. A build from
  before it still opens an upgraded database and ignores the new tables, with
  one exception: it cannot read a sync position that a reset left blank
  (`ValueError` from `get_sync_cursor`), so run a reset only with current code.

### Fixed
- **The Claude Code adapter now reads real Claude Code sessions.** It read
  only a top-level `content` field. Real transcripts nest the text under
  `message.content`, so every real session parsed to nothing and the adapter
  fetched 0 items. Verified against a live transcript: 0 items before, the full
  conversation after. The test fixtures used a flat `{"type": "human",
  "content": ...}` shape Claude Code never writes, so the suite stayed green.
  The adapter now reads `message.content` (the flat shape still works) and
  skips two kinds of entry that aren't the human's words: `isMeta` entries
  (harness-injected skill bodies, command caveats, agent reports) and
  `isSidechain` entries. Sidechain entries make up every subagent transcript
  under `<session>/subagents/`, where the "user" is the parent agent, so those
  files ingest as nothing. `session_files(since)` and `source_id_for(path)` are
  now public, so anything else that reads sessions sees exactly the files
  ingest reads. A session's date is the first spoken message's timestamp (an
  `isMeta` entry's is never used). Known limitation: an existing install's
  `claude-code` sync position has already moved past older sessions, so only
  sessions that change from now on are captured until it is reset with
  `revien sync reset claude-code`.
- **Auto-sync fires immediately at daemon startup**, then every interval — no more
  silent 6-hour wait before the first sync of connected adapters.
- **Pre-existing duplicate session contexts stop growing.** The first keyed ingest of a
  session that was synced before this release ADOPTS the newest of its old unkeyed
  context nodes (stamps and refreshes it) instead of appending yet another copy. Known
  limitation: the older historical duplicates remain in the graph — retroactive merge
  is out of scope here; the consolidate (dream) pass is the future home for that cleanup.
- **A date is shown as "when it was said" only when it is.** Session adapters (Claude Code, Codex) stamp the earliest message timestamp in the file instead of the file's mtime; mtime-derived times (file watcher, session files with no message timestamps) are labelled `recorded_at_source=mtime`, never rendered as a date, and never trigger the "dates in brackets" note. A keyed refresh from an mtime source keeps the earlier `recorded_at`. `IngestionInput.timestamp_source` (`content` | `capture` | `mtime` | `import`) is stamped on nodes and carried on recall results (`recorded_at_source`). Rows ingested before the source existed keep their old rendering.
- **The speaker's calendar day is kept.** `recorded_at` is serialized in its own UTC offset (naive = UTC), so a 9:30pm-EDT message renders as that day everywhere.
- **Hermes and MCP stores carry a capture time** (`capture` source) when the caller gives none.
- **The context fence strips only the exact "dates in brackets" note Revien emits,** not any user line that starts the same way.
- **Benchmark layer status is read live on db-cache hits** (a dead embedder at recall time now exits 3 / is labelled, instead of reporting the snapshot's status); the checkpoint fingerprint covers the benchmark's own source; the cache compares embedder dimension.


### Extensions: an outside package can add node types and edge types (docs/EXTENSIONS.md)
- **`revien.extensions` is the plug-in point.** `register_node_type(value, *, description="", dedup=True)` and `register_edge_type(value, *, description="")` add a type; `registered_node_types()`, `registered_edge_types()`, `all_node_type_values()`, `all_edge_type_values()`, `load_extensions()` and `loaded_extensions()` read the registry. A value is lowercase snake_case and not a built-in. Registering the same value again with the same arguments does nothing; with different ones it raises `ExtensionRegistrationError`. The registry is process-wide, thread-safe and in memory only: nothing is written to the database, the disk or the network, and no schema change or migration is involved.
- **Extensions are found in two places only:** the entry-point group `revien.extensions` of installed packages, and `REVIEN_EXTENSIONS=package.module:function,...`. Revien imports only the modules those name. Each loads once per process when the first `GraphStore` opens (`revien import` loads them before it reads its file). One that cannot be imported, is not callable, raises, or calls `sys.exit()` is an `ExtensionLoadError` naming it, where it was configured and the cause; it is never skipped, it is raised again on every later attempt, the store does not open, and the CLI prints `Error: ...` and exits 1.
- **`NodeType("recipe")` and `EdgeType("pairs_with")` work after registration** everywhere a value is parsed: store reads, `Node`, `Edge` and `Graph`, `import_graph`, `POST /v1/graph/import`, `revien import`, `GET /v1/nodes?node_type=`, `POST /v1/edges`. They do it through the enums' `_missing_` hook, which returns a real member of the enum class. Registered types are not listed by `list(NodeType)` or `NodeType.__members__`, so the pydantic JSON schema, the OpenAPI document, every built-in output and every `--help` text are unchanged. `POST /v1/edges` names registered edge types in its "Valid:" list. Checked on Python 3.10 to 3.13 and pydantic 2.0.3 to 2.14.1.
- **A database that holds a type nobody registered is refused when it opens**, with `UnknownTypeError` (a `ValueError`) naming each type, how many rows hold it and the two possible causes (an extension that is not installed or loaded, or a database from a newer Revien). The check reads only the two type columns, on its own connection, before the store opens its connection, switches the database to WAL, creates a table or runs a migration; the file is left byte for byte as it was. No row is read as another type, rewritten or dropped. This replaces the `'x' is not a valid NodeType` that came from deep inside a read. A row of an unregistered type that another process writes after the open raises the same error when it is read. When a graph file fails to validate because of an unregistered type, `revien import` and `POST /v1/graph/import` now add a line saying which types and how to register them. The open-time check is one index probe per distinct type (0.2 ms on a database of 600,000 rows).
- **An extension type is handled like a generic claim.** It is recalled (and weighted by `REVIEN_TYPE_WEIGHTS`, `REVIEN_TYPE_HALF_LIFE_DAYS` and `prefer_types` by its value), forgotten, deleted, exported and imported like a fact. The one declaration is `dedup=False`, which keeps a node type out of extraction dedup so every candidate becomes its own node. Vault notes render built-in claim types only: an extension node is neither rendered nor removed.
- **The egress gate reports an entry-point load** (`.load()` with no arguments, or `EntryPoint.load(x)`) like a dynamic import, and allows exactly one: the statement in `_run` in `revien/extensions.py` (by file, function and statement; the file is not pinned). `entry_points(...)` alone only reads metadata and imports nothing, so it is not reported.
- **Not in this release:** subclassing or replacing the retrieval engine, scorer or extractors from an extension, unregistering or renaming a type, and a read-only mode for a database with unregistered types.
- The forget inventory is unchanged except for the reason it gives for excluding the `node_type` and `edge_type` columns (their values are built-in names or names an extension registered in code).


## [0.3.0] — 2026-07-11

Smarter by default. Retrieval quality jumped for every user with zero config —
and memory learned to hold tension and time.

### Added
- **Cross-encoder reranker, ON by default.** A local 23MB int8 model rescores the
  top-20 candidates reading query and memory together. Full-scale verified:
  conversational recall@10 0.514 → 0.593 (+15%), recall@1 0.197 → 0.386 (+95%),
  MRR +57% at p50 261ms; vault recall@10 0.884 → 0.942, MRR 0.959. `REVIEN_RERANK=0`
  opts out and restores the 85ms path byte-identically; fp32/deeper-head knobs reach
  0.661 for latency-tolerant consumers. The whole latency-quality dial is measured,
  banked, and documented — every point verified at full scale, $0, zero egress.
- **Tension as first-class memory (COEXIST).** Two affirmative claims pulling in
  opposite directions ("I want closeness" / "I want space") now BOTH stay live, with
  the tension drawn as a `conflicts_with` edge instead of one claim silently
  superseding the other. Opt-in recognizer (`REVIEN_TENSION_BACKEND`, local Ollama
  default, cloud disclosed); human queue resolution ("both true") included. Surfaced
  via `revien tensions`, `GET /v1/tensions`, and `include_tensions` on recall.
- **Bi-temporal validity.** Supersession closes the old fact's validity window and
  opens the new one's at the transition instant. `recall(as_of=...)` — also
  `revien recall --as-of` and the REST `as_of` field — answers "what was true THEN":
  a superseded fact whose window covers the queried moment comes back.
- **`POST /v1/edges`** for explicit typed edges, `conflicts_with` edge type,
  `include_context` on the recall API, `REVIEN_DB_PATH` env fallback for direct
  ASGI/Docker use.
- **Weighted graph walk** (path strength from edge weights, `REVIEN_EDGE_WEIGHT_BLEND`)
  — measured inert for semantic-first ranking, shipped default-off for graph-only
  and identity-memory flows.

### Fixed
- Entity extraction no longer fuses words across newlines into phantom entities
  ("Deployment\nRuns").
- Benchmark checkpoint and ingest-cache identity now include the env knobs and code
  that produced them — a knob or code change can never silently resume or reuse
  stale data (two real near-misses closed).

## [0.2.1] — 2026-07-07

### Fixed
- **First-install semantic load.** On a cold model cache — every fresh `pip install`, before
  the model is fetched — the embedding model failed to download and the semantic layer
  silently degraded to graph-only (recall@10 ~0.05 instead of ~0.51). The offline-first
  loader set `HF_HUB_OFFLINE=1` as an env var, but `huggingface_hub` freezes that into a
  module constant at import, locking the process offline so the download fallback could
  never fire. Now uses fastembed's per-call `local_files_only=True` parameter: warm cache
  loads locally (zero network), cold cache downloads once. Caught by CI's cold cache — a
  warm dev machine could not reproduce it.

## [0.2.0] — 2026-07-07

The recall-and-sovereignty release. Retrieval went from a keyword-matching baseline to a
semantic-first hybrid, measured honestly on two separate corpora, with a benchmark harness
that has already caught the project's own bugs.

### Added
- **Semantic retrieval as core spine.** `sqlite-vec` + `fastembed` are now core
  dependencies. Local, on-device embeddings (`bge-small`, 384-dim) — still $0, still zero
  network on the default path. Graph-only recall remains available (`REVIEN_SEMANTIC=0`)
  but the degrade is now **loud**: a warning per recall and a `semantic_note` on every
  response. `REVIEN_SEMANTIC=require` makes a broken layer fatal.
- **Obsidian vault support (second corpus, AND-not-OR).** `revien connect obsidian`,
  `revien sync-vault`, `revien distill-vault`. Ingest chunks notes by heading and
  transcribes `[[wikilinks]]` into graph edges; distill writes memory back into the vault
  as provenance-tagged markdown that never re-ingests itself.
- **Curated shield.** Human-authored vault claims can never be silently auto-superseded by
  machine-extracted ones — contradictions route to a review queue.
- **Benchmark instruments.** Per-query miss taxonomy (`never_extracted` / `no_anchors` /
  `walk_depth_miss` / `disconnected` / `filtered_out` / `outranked`), a ranking-knob sweep
  harness with a pristine-ingest cache, a dedicated vault eval, and a false-merge audit
  surface. Reproducible results JSONs in `results/`.
- **Entity normalization** (case, separators, possessives, leading articles) applied
  everywhere labels meet, plus curated-entity mention linking so a turn saying
  "atlas-server" attaches to the entity "Atlas Server".
- **Loud extractor fallback.** LLM extraction failures now escalate once per outage instead
  of scrolling past — the aggregate signal that a silent regex fallback had masked.
- Env-tunable scoring knobs; `semantic_active` / `semantic_note` on recall responses;
  content-listener hooks that keep embeddings in sync with node edits.

### Changed
- **Recency now scores content time** (`recorded_at`), not last-access time, so "recent"
  means recently *true*, not recently *touched*. Default half-life 7d → **365d**.
- **Frequency is usage-driven, not retrieval-driven.** `recall()` no longer touches its own
  results by default (`REVIEN_TOUCH_ON_RECALL` off) — the old self-reinforcing loop was a
  popularity signal masquerading as relevance. `mark_used()` feeds frequency now.
- **Verbatim turns are stored as ground truth** (`EXTRACTED`, confidence 1.0), matching the
  schema definition — previously the rule extractor stored them as `inferred`/0.5, which
  half-weighted the user's own words and put them on a decay path.

### Fixed
- **Recall latency: ~950ms → 85ms (p50).** The dominant cost was a training-loop bug that
  exported the entire signal history on *every* recall to attempt a training run that could
  never succeed. Also: single-pass graph walk, bulk node/edge queries, and SQL-side keyword
  search replace per-node round-trips and a full-table Python scan. The `<100ms` retrieval
  tests pass for the first time.
- Offline-first model loading — no metadata revalidation, no silent re-downloads, closing a
  real zero-network gap and a startup hang.

### Measured (reproducible, $0, 0 network calls)
- Conversational (LoCoMo, 1,986 QA): recall@10 **0.514**, MRR 0.323, p50 85ms.
- Vault (43 QA): recall@10 **0.884**; attachment rate 1.00 clean-label / 0.75 fragile.

## [0.1.0]

Initial release: graph-based memory engine, three-factor scoring, REST API, Claude Code /
file-watcher / OpenAI / LangChain / Ollama adapters.
