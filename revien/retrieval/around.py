"""The conversation around what recall found (docs/AROUND.md).

A recalled claim is one sentence. What it means is often in the lines beside
it: the question it answers, the "yes, that one" after it. Asked for, recall
hands over some of those lines too, word for word, beside its results and
never in place of them.

Two ways a conversation is stored, one way to read it. A session kept as one
text has its neighbours above and below in that text. A chat captured one
message at a time has them in the stored messages before and after it with the
same session key. Reading runs from one into the other.

Most of what is said never becomes a claim, and a line no claim was taken from
has no result to stand beside. So the lines themselves are searched too, by the
words of the question.

Everything is read from the store when it is asked for and nothing is kept, so
a forget, an archive or an edit changes it at once.
"""

import math
import re
from collections import OrderedDict
from dataclasses import dataclass
from datetime import datetime
from typing import Dict, List, Optional, Set, Tuple

from revien.graph.schema import Node, NodeType
from revien.retrieval.bm25 import tokenize

#: Lines read either side of a find.
REACH = 6
#: A longer line (a pasted log, a long reply) is cut around the find.
LINE_CHARS = 600
#: The share of the lines that goes to finds with what surrounds them. The rest
#: goes to more finds, one line each.
SURROUNDED = 0.5
#: Lines looked at closely in one search by words.
CLOSE_LOOKS = 20_000
#: The most lines one recall may ask for.
AROUND_MAX = 100

#: (stored conversation, line number in its text)
Place = Tuple[str, int]
#: A place to start from: the result said there (None: a line found by its
#: words), the stored conversation, the character.
Seed = Tuple[Optional[str], Node, int]

_ENDINGS = ("ing", "ed", "es", "s")


def _lower(text: str) -> str:
    """Lower case with every letter in its place: a few grow when lowered."""
    low = text.lower()
    return low if len(low) == len(text) else "".join(
        c.lower() if len(c.lower()) == 1 else c for c in text)


def _stem(word: str) -> str:
    for end in _ENDINGS:
        if word.endswith(end) and len(word) - len(end) >= 3:
            return word[:-len(end)]
    return word


@dataclass
class Passage:
    """Neighbouring lines of one conversation, in the order they were said."""
    text: str
    #: The results these lines surround. Empty: found by the words of the question.
    around: List[str]
    context_ids: List[str]
    recorded_at: Optional[datetime]
    recorded_at_source: Optional[str]

    def to_dict(self) -> Dict:
        return {
            "text": self.text, "around": self.around,
            "context_ids": self.context_ids,
            "recorded_at": self.recorded_at.isoformat() if self.recorded_at else None,
            "recorded_at_source": self.recorded_at_source,
        }


class Surroundings:
    def __init__(self, store, source_filter: Optional[List[str]] = None,
                 as_of: Optional[datetime] = None):
        self.store = store
        self.sources = source_filter
        self.as_of = as_of
        self._contexts: Dict[str, Node] = {}
        self._lines: Dict[str, List[Tuple[int, str]]] = {}
        self._beside: Dict[Tuple[str, bool], Optional[Node]] = {}
        #: Stored messages of several lines that are results themselves. Their
        #: text is whole there, so no passage says it again.
        self._whole: Set[str] = set()

    def passages(self, node_ids: List[str], room: int, query: str = "") -> List[Passage]:
        """Up to ``room`` lines: around these results, and around the lines
        that have the words of ``query``. Best first."""
        homes = self._homes(node_ids)
        said = [(i, *homes[i][0]) for i in node_ids if i in homes]
        seeds = self._take_turns(self._found_by_words(query, room), said)
        order: List[Place] = []              # as chosen
        whose: Dict[Place, List[str]] = {}
        after: Dict[Place, Place] = {}       # each line's next one, where read
        centre: Dict[Place, int] = {}

        def choose(places, node_id, limit):
            for place in places:
                if place not in whose:
                    if len(order) >= limit:
                        continue
                    order.append(place)
                    whose[place] = []
                if node_id and node_id not in whose[place]:
                    whose[place].append(node_id)

        starts, in_results = [], set()
        for node_id, ctx, at in seeds:
            here = (ctx.node_id, self._line_at(ctx, at))
            centre.setdefault(here, at)
            starts.append((node_id, here))
            if node_id == ctx.node_id:       # the result is this very line
                in_results.add(here)

        def surround(limit):
            for node_id, here in starts:
                if len(order) >= limit:
                    return
                choose(self._window(here, after), node_id, limit)

        surround(math.ceil(room * SURROUNDED))
        for node_id, here in starts:
            if len(order) >= room:
                break
            if here not in in_results and here[0] not in self._whole:
                self._window(here, after, reach=1)      # joins it to a chosen neighbour
                choose([here], node_id, room)
        surround(room)
        return self._put_together(order, whose, after, centre)

    @staticmethod
    def _take_turns(a: List[Seed], b: List[Seed]) -> List[Seed]:
        return [x for i in range(max(len(a), len(b))) for x in (*a[i:i + 1], *b[i:i + 1])]

    # ── lines found by their words ─

    def _found_by_words(self, query: str, room: int) -> List[Seed]:
        """The ``room`` best lines of all stored conversations by Okapi BM25,
        with the endings of a word ("moved", "moving") set aside."""
        stems = list(dict.fromkeys(
            _stem(w) for w in tokenize(query) if len(w) > 1 or w.isdigit()))
        if not stems:
            return []
        # First how often each word stands anywhere, which is quick. Then a
        # close look at the lines holding the rarer ones: a word on every
        # other line says little, and only adds to a line already found.
        lines = letters = 0
        times = dict.fromkeys(stems, 0)
        holding: Dict[str, Dict[str, int]] = {w: {} for w in stems}

        def count(ctx_id: str, text: str) -> None:
            nonlocal lines, letters
            lines += text.count("\n") + 1
            letters += len(text)
            low = _lower(text)
            for word in stems:
                n = low.count(word)
                if n:
                    times[word] += n
                    holding[word][ctx_id] = n

        self.store.each_context_text(count, self.sources)
        leading, looked = [], 0
        for word in sorted((w for w in stems if times[w]), key=times.get):
            if leading and looked + times[word] > CLOSE_LOOKS:
                break
            leading.append(word)
            looked += times[word]
        if not leading:
            return []
        where = set().union(*(holding[w] for w in leading))
        partial = looked > CLOSE_LOOKS
        if partial:                  # only words that are everywhere: newest first
            where, looked = set(), 0
            for ctx_id, n in reversed(holding[leading[0]].items()):
                if where and looked + n > CLOSE_LOOKS:
                    break
                where.add(ctx_id)
                looked += n
        words = re.compile(r"\b(%s)(?:%s)?\b" % (
            "|".join(map(re.escape, sorted(stems, key=len, reverse=True))),
            "|".join(_ENDINGS)), re.IGNORECASE)
        hits: Dict[Tuple[str, int], List] = {}   # (conversation, start of line)

        def look(ctx_id: str, text: str) -> None:
            if ctx_id not in where or ctx_id in self._whole:
                return
            low, starts = _lower(text), {}
            for word in leading:
                at = low.find(word)
                while at >= 0:
                    end = text.find("\n", at)
                    end = len(text) if end < 0 else end
                    starts[text.rfind("\n", 0, at) + 1] = end
                    at = low.find(word, end)
            for start in sorted(starts):
                end, first, counts = starts[start], None, {}
                for m in words.finditer(text[start:end]):
                    first = m.start() if first is None else first
                    word = m.group(1).lower()
                    counts[word] = counts.get(word, 0) + 1
                if counts:
                    hits[ctx_id, start] = [start + first, end - start, counts]

        self.store.each_context_text(look, self.sources)
        having: Dict[str, int] = {}
        for _, _, counts in hits.values():
            for word in counts:
                having[word] = having.get(word, 0) + 1
        for word in having:
            if word in times and (word not in leading or partial):   # not every line was looked at
                having[word] = min(lines, times[word])
        rare = {w: math.log(1 + (lines - n + 0.5) / (n + 0.5)) for w, n in having.items()}
        usual = max(1.0, letters / lines)

        def score(hit) -> float:
            _, long, counts = hit
            damp = 1.2 * (0.25 + 0.75 * long / usual)
            return sum(rare[w] * n * 2.2 / (n + damp) for w, n in counts.items())

        ranked = sorted(hits, key=lambda k: -score(hits[k]))   # ties: as stored
        out: List[Seed] = []
        for i in range(0, len(ranked), 200):
            nodes = self.store.get_nodes_bulk({c for c, _ in ranked[i:i + 200]})
            for key in ranked[i:i + 200]:
                ctx = nodes.get(key[0])
                if ctx is not None and self._may_show(ctx):
                    ctx = self._contexts.setdefault(ctx.node_id, ctx)
                    out.append((None, ctx, hits[key][0]))
                    if len(out) >= room:
                        return out
        return out

    # ── where a result was said ─

    def _homes(self, node_ids: List[str]) -> Dict[str, List[Tuple[Node, int]]]:
        """{result: [(stored conversation, character)]}: the newest place each
        result was said. A result whose words are in no stored conversation (a
        model reworded them) has none, and none is guessed."""
        nodes = self.store.get_nodes_bulk(node_ids)
        claims = [i for i in node_ids if nodes.get(i) is not None
                  and nodes[i].node_type not in (
                      NodeType.CONTEXT, NodeType.ENTITY, NodeType.TOPIC, NodeType.SKILL)]
        said = self.store.said_bulk(claims)
        joined = self.store.contexts_of(claims)
        self._whole = {i for i, n in nodes.items() if n.node_type is NodeType.CONTEXT
                       and "\n" in n.content.strip()}
        out: Dict[str, List[Tuple[Node, int]]] = {}
        for i in node_ids:
            node = nodes.get(i)
            if node is None:
                continue
            if node.node_type is NodeType.CONTEXT:
                found = [(node, 0)]
            elif i in said:
                places = {r["context_id"]: r["from_char"] for r in said[i]
                          if r["from_char"] is not None}
                found = []
                for ctx in joined.get(i, ()):
                    at = places.get(ctx.node_id)
                    if at is None:
                        at = ctx.content.find(node.content) if node.content else -1
                    if at >= 0:
                        found.append((ctx, at))
            else:
                continue
            found = [(c, a) for c, a in found if self._may_show(c)]
            if found:
                best = max(found, key=lambda f: (
                    f[0].recorded_at is not None, str(f[0].recorded_at or ""), f[0].node_id))
                self._contexts[best[0].node_id] = best[0]
                out[i] = [best]
        return out

    def _may_show(self, ctx: Node) -> bool:
        if ctx.invalidated_at is not None:
            return False
        if self.sources is not None and ctx.origin_runtime not in self.sources:
            return False
        if self.as_of is not None and ctx.recorded_at is not None:
            said, asked = ctx.recorded_at, self.as_of
            if (said.tzinfo is None) != (asked.tzinfo is None):
                said, asked = said.replace(tzinfo=None), asked.replace(tzinfo=None)
            return said <= asked
        return True

    # ── walking along a conversation ─

    def _text_lines(self, ctx_id: str) -> List[Tuple[int, str]]:
        """(start, line) of every line with something on it."""
        if ctx_id not in self._lines:
            out, at = [], 0
            for line in self._contexts[ctx_id].content.split("\n"):
                if line.strip():
                    out.append((at, line))
                at += len(line) + 1
            self._lines[ctx_id] = out
        return self._lines[ctx_id]

    def _line_at(self, ctx: Node, char: int) -> int:
        found = 0
        for n, (start, _) in enumerate(self._text_lines(ctx.node_id)):
            if start > char:
                break
            found = n
        return found

    def _step(self, place: Place, forward: bool) -> Optional[Place]:
        ctx_id, n = place
        n += 1 if forward else -1
        if 0 <= n < len(self._text_lines(ctx_id)):
            return ctx_id, n
        while True:
            ctx = self._neighbour(ctx_id, forward)
            if ctx is None:
                return None
            ctx_id = ctx.node_id
            if ctx_id in self._whole:        # its own surroundings go on from there
                return None
            lines = self._text_lines(ctx_id)
            if lines:
                return ctx_id, 0 if forward else len(lines) - 1

    def _neighbour(self, ctx_id: str, forward: bool) -> Optional[Node]:
        key = (ctx_id, forward)
        if key not in self._beside:
            ctx = self._contexts[ctx_id]
            other = (self.store.next_context_in_session(ctx) if forward
                     else self.store.previous_context_in_session(ctx))
            # The same session key under another runtime or project is another
            # conversation. One that may not be shown ends the passage: lines
            # from its far side would read as if nothing were missing.
            if other is not None and (
                    (other.origin_runtime, other.project_key)
                    != (ctx.origin_runtime, ctx.project_key)
                    or not self._may_show(other)):
                other = None
            if other is not None:
                other = self._contexts.setdefault(other.node_id, other)
            self._beside[key] = other
        return self._beside[key]

    def _window(self, here: Place, after: Dict[Place, Place],
                reach: int = REACH) -> List[Place]:
        """The line and those around it, nearest first. In a message that is
        whole in the results: only the lines before and after the message."""
        lines = self._text_lines(here[0])
        if not lines:
            return []
        out, back, on = [here], here, here
        if here[0] in self._whole:
            out, back, on = [], (here[0], 0), (here[0], len(lines) - 1)
        for _ in range(reach):
            if back is not None:
                before = self._step(back, False)
                if before is not None:
                    after[before] = back
                    out.append(before)
                back = before
            if on is not None:
                nxt = self._step(on, True)
                if nxt is not None:
                    after[on] = nxt
                    out.append(nxt)
                on = nxt
        return out

    # ── what is handed over ─

    def _put_together(self, order, whose, after, centre) -> List[Passage]:
        chosen = OrderedDict.fromkeys(order)
        follows = {b for a, b in after.items() if a in chosen and b in chosen}
        passages = []
        for start in order:
            if start in follows:
                continue
            run, place = [], start
            while place in chosen and place not in run:
                run.append(place)
                place = after.get(place)
            first = self._contexts[run[0][0]]
            passages.append((min(order.index(p) for p in run), Passage(
                text="\n".join(self._shown(p, centre.get(p)) for p in run),
                around=list(OrderedDict.fromkeys(i for p in run for i in whose[p])),
                context_ids=list(OrderedDict.fromkeys(p[0] for p in run)),
                recorded_at=first.recorded_at,
                recorded_at_source=(first.metadata or {}).get("recorded_at_source"))))
        return [p for _, p in sorted(passages, key=lambda x: x[0])]

    def _shown(self, place: Place, at: Optional[int]) -> str:
        start, line = self._text_lines(place[0])[place[1]]
        if len(line) <= LINE_CHARS:
            return line
        left = 0 if at is None else min(
            max(0, at - start - LINE_CHARS // 2), len(line) - LINE_CHARS)
        cut = line[left:left + LINE_CHARS]
        return ("..." if left else "") + cut + (
            "..." if left + LINE_CHARS < len(line) else "")
