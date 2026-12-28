"""Facts-only recall: what is current, and nothing about how it came to be.

The rules that decide what is current are the ones observations use
(revien/observations.py): an explicit, newer correction ends what was said
before it, a bare contradiction settles nothing, an exception stands beside.
Here they are applied to every recalled claim, whether or not anyone gathered
it into an observation, and only the outcome is shown:

* CURRENT     returned, in the words it is stored with;
* SUPERSEDED  left out. What took its place is returned instead;
* UNSETTLED   left out, both sides. Neither is passed off as a fact;
* REPRIMAND   left out, even where it holds a useful fact. Said cleanly
              elsewhere, that is returned instead. Nothing is cut out of it or
              reworded.

The person's words come first. What a model wrote about them never outweighs
them, and where such a note says that something has changed since, neither is
returned.
"""

import re
from dataclasses import dataclass, field, replace
from typing import Dict, Iterable, List, Optional, Set, Tuple

from revien.graph.schema import Node, NodeType
from revien.observations import (
    _CLAUSES, _SAID_AT, _SELF, _TWISTED, Meaning, Observer, Quote, _newest, _opposed,
    _words, meaning,
)
from revien.reprimand import telling_off

CURRENT, SUPERSEDED, UNSETTLED, REPRIMAND = (
    "current", "superseded", "unsettled", "reprimand")

#: Not facts: whole conversations, keywords, and instructions.
_LEFT_OUT = {NodeType.CONTEXT.value, NodeType.TOPIC.value, NodeType.SKILL.value}
#: Text written for any reader, so its "you" is not the assistant.
_FOR_ANYONE = {"obsidian", "file", "readwise"}
_POINTS = re.compile(r"\b(?:it|that|this|them|those|these|one|ones|any)\b", re.I)
_SENTENCE_END = re.compile(r"[.!?](?=\s|$)|\n")


def _sentence_around(text: str, words: str) -> Optional[str]:
    """The sentence of ``text`` that ``words`` stand in, or None."""
    at = text.find(words)
    if at < 0 or not words:
        return None
    start = max([m.end() for m in _SENTENCE_END.finditer(text, 0, at)], default=0)
    end = _SENTENCE_END.search(text, max(at, at + len(words) - 1))
    found = text[start:end.end() if end else len(text)]
    return re.sub(r"^\s*(?:User|Assistant|Human|AI): ", "", " ".join(found.split()))


@dataclass
class Standing:
    status: str
    because: List[Quote] = field(default_factory=list)

    def to_dict(self) -> Dict:
        return {"status": self.status, "because": [
            {**q.to_dict(), "speaker": {True: "user", False: "assistant"}.get(
                q.person, "unknown")} for q in self.because]}


class CurrentFacts:
    def __init__(self, store, assistant_names: Iterable[str] = (),
                 person_names: Iterable[str] = ()):
        self.store = store
        self.assistant_names = tuple(assistant_names)
        self.observer = Observer(store)
        self.alias = self.observer._alias()
        # A note calls the person by name, or "the user": that is "I".
        self._person = re.compile(
            r"^(?:the )?(?:user|%s)(?:'s\b)?" % "|".join(
                re.escape(n.strip()) for n in person_names if n.strip())
            if any(n.strip() for n in person_names) else r"^(?:the )?user\b",
            re.IGNORECASE)

    # ── every live statement that may bear on these claims ─

    def _meaning(self, text: str, person: Optional[bool]) -> Meaning:
        text = self.alias(text)
        if person is not True:
            text = self._person.sub("I", text)
        return meaning(text)

    def _candidates(self, ids: Iterable[str]) -> Dict[str, Node]:
        """The claims asked about, every live claim about the same thing, and
        what is on record as disagreeing with any of them, whatever its words."""
        ids = set(ids)
        claims = self._about(ids | self.store.disputed_with(ids))
        claims.update({i: n for i, n in self.store.get_nodes_bulk(
            self.store.disputed_with(claims)).items() if n})
        return claims

    def _about(self, ids: Iterable[str]) -> Dict[str, Node]:
        claims = {i: n for i, n in self.store.get_nodes_bulk(ids).items() if n}
        about = [q.means for q in self._quotes(claims)]
        things = {m.thing for m in about if m.thing}
        topics = {m.topic for m in about if m.topic}
        if not things and not topics:
            return claims
        rx = re.compile(r"\b(?:%s)" % "|".join(map(re.escape, things)), re.I) \
            if things else None
        from revien.fact_change import _dim
        near, pointing = set(), set()
        for nid, content in self.store.live_claim_texts():
            text = self.alias(content)
            if (rx and rx.search(text)) or (topics and _dim(text) in topics):
                near.add(nid)
            elif _POINTS.search(text):
                pointing.add(nid)
        if rx and pointing:
            # "Not dark roast, I don't drink it any more" is stored as "I
            # don't drink it any more". What "it" is stands in its sentence.
            linked = self.store.claims_of_contexts_with(things, pointing)
            held = {i: n for i, n in self.store.get_nodes_bulk(linked).items() if n}
            near |= {q.claim_id for q in self._quotes(held)
                     if rx.search(self.alias(q.text))}
        near -= set(claims)
        claims.update({i: n for i, n in self.store.get_nodes_bulk(near).items() if n})
        return claims

    def _quotes(self, claims: Dict[str, Node]) -> List[Quote]:
        """What each claim rests on: the person's sentences where they are on
        record, else the claim's own words in the sentence they came from."""
        quotes, _ = self.observer.quotes(claims, self.alias)
        quotes = [q for q in quotes if q.live]
        theirs = {q.claim_id for q in quotes}
        rest = [c for c in claims if c not in theirs]
        said = self.store.said_bulk(rest)
        sources = self.store.contexts_of(rest)
        for cid in rest:
            node = claims[cid]
            words = " ".join(node.content.split())
            person = None
            if said[cid]:
                # On record as a model's. The person's own words can be on
                # record too with no place left for them: then it is unknown.
                person = False if all(
                    r["speaker"] != "user" for r in said[cid]) else None
            text, ctx_id = node.content, f"claim:{cid}"
            for ctx in sources.get(cid, ()):
                found = _sentence_around(ctx.content, node.content)
                if found:
                    text, ctx_id = found, ctx.node_id
                    break
            source = (node.metadata or {}).get("recorded_at_source")
            if node.invalidated_at is None:
                quotes.append(Quote(
                    text=" ".join(text.split()), claim_id=cid, context_id=ctx_id,
                    conversation=ctx_id, place=0, live=True, own=True,
                    said_at=node.recorded_at if source in _SAID_AT else None,
                    said_at_source=source if source in _SAID_AT else None,
                    means=self._meaning(words if len(text) > 400 else text, person),
                    person=person, runtime=node.origin_runtime))
        return quotes

    # ── what stands ───────────────────────────────────────

    def _telling_off(self, q: Quote, claim: Optional[Node]) -> bool:
        anyone = q.runtime in _FOR_ANYONE or bool(
            claim and (claim.metadata or {}).get("curated"))
        return telling_off(q.text, q.person, self.assistant_names,
                           to_assistant=not anyone) is not None

    @staticmethod
    def _denied(q: Quote) -> Set[str]:
        """What a reprimand says is not so, by its words. "Stop suggesting
        dark roast, I don't drink it" says it of dark roast, though the clause
        that denies it names nothing."""
        parts = [p for p in re.split(r"[,;:.!?]+\s+|\s-+\s", q.text) if p.strip()]
        out: Set[str] = set()
        speaking = False
        for part in (c for p in parts for c in _CLAUSES.split(p) if c):
            m = meaning(part)
            speaking = speaking or bool(_SELF.search(part.lower()))
            if speaking and (not m.positive or m.changed) and (
                    m.words or not _TWISTED.search(part.lower())):
                out |= m.words or _words(q.text.replace("\u2019", "'").lower())
        return out

    def _speaks_against(self, o: Quote, q: Quote, marked) -> bool:
        if o is q:
            return False
        if _opposed(o, q, marked):
            return True
        return (id(o) in self._rebukes and q.means.positive and bool(q.means.words)
                and q.means.words <= self._rebukes[id(o)])

    def weigh(self, ids: Iterable[str]) -> Tuple[List[Quote], Dict[int, Standing]]:
        """Every quote that bears on these claims, and how each stands (by
        ``id()`` of the quote)."""
        claims = self._candidates(ids)
        quotes = self._quotes(claims)
        marked = self.observer._marked(claims) | self.store.open_candidate_pairs(claims)
        rude = {id(q) for q in quotes if self._telling_off(q, claims.get(q.claim_id))}
        self._rebukes = {id(q): self._denied(q) for q in quotes if id(q) in rude}
        # Two statements can only disagree about one thing (the same last word
        # or the same words), so only those are compared.
        near: Dict[object, List[Quote]] = {}
        for q in quotes:
            for k in {q.means.thing, q.means.words} | self._rebukes.get(id(q), set()):
                near.setdefault(k, []).append(q)
        by_claim: Dict[str, List[Quote]] = {}
        for q in quotes:
            by_claim.setdefault(q.claim_id, []).append(q)
        partner: Dict[str, Set[str]] = {}
        for pair in marked:
            for a in pair:
                partner.setdefault(a, set()).update(pair - {a})
        topical: Dict[str, List[Quote]] = {}
        for q in quotes:
            if q.means.topic:
                topical.setdefault(q.means.topic, []).append(q)

        against: Dict[int, List[Quote]] = {}
        for q in quotes:
            pool = {id(o): o for k in (q.means.thing, q.means.words) for o in near[k]}
            pool.update((id(o), o) for o in topical.get(q.means.topic, ()))
            pool.update((id(o), o) for c in partner.get(q.claim_id, ())
                        for o in by_claim.get(c, ()))
            against[id(q)] = [o for o in pool.values()
                              if self._speaks_against(o, q, marked)]

        def changes(o: Quote) -> bool:
            return o.means.changed and not o.means.unclear

        ended = {id(q): [o for o in against[id(q)]
                         if changes(o) and q.before(o) and (o.person or not q.person)]
                 for q in quotes}
        out: Dict[int, Standing] = {}
        for q in quotes:
            if id(q) in rude:
                out[id(q)] = Standing(REPRIMAND)
            elif ended[id(q)]:
                out[id(q)] = Standing(SUPERSEDED, ended[id(q)])
            else:
                open_ = []
                for o in against[id(q)]:
                    if ended[id(o)]:
                        continue            # itself a thing of the past
                    if q.person and not o.person and not (changes(o) and q.before(o)):
                        continue            # a note, against the person's word
                    open_.append(o)
                out[id(q)] = Standing(UNSETTLED, open_) if open_ else Standing(CURRENT)
        return quotes, out

    # ── recall ────────────────────────────────────────────

    def _text(self, q: Quote, claim: Node) -> str:
        """The claim's stored words where they say what its sentence says, and
        the sentence where they do not ("love tea", of "I used to love tea")."""
        words = " ".join(claim.content.split())
        m = self._meaning(words, q.person)
        same = q.own and (m.key, m.changed) == (q.means.key, q.means.changed)
        return claim.content if same else q.text

    def pick(self, ranked: List, top_n: int,
             runtimes: Optional[List[str]] = None,
             without: Iterable[str] = ()) -> List:
        """The first ``top_n`` current facts of ``ranked`` results, best
        first. Only the words, the date and the origin of each are passed on.
        ``without``: node types the caller left out, which a claim that takes
        another's place has to respect as well."""
        without = set(without)
        ranked = [r for r in ranked if r.node_type not in _LEFT_OUT]
        out: List = []
        seen: Set[str] = set()
        step = max(20, 2 * top_n)
        for start in range(0, len(ranked), step):
            if len(out) >= top_n:
                break
            batch = ranked[start:start + step]
            quotes, standing = self.weigh(
                r.node_id for r in batch if r.node_type != NodeType.ENTITY.value)
            by_claim: Dict[str, List[Quote]] = {}
            for q in quotes:
                by_claim.setdefault(q.claim_id, []).append(q)
            claims = self.store.get_nodes_bulk(by_claim)
            for r in batch:
                if r.node_type == NodeType.ENTITY.value:
                    if telling_off(r.content, None, self.assistant_names) is None:
                        out.append(self._bare(r, r.content, r.label))
                    continue
                q = self._current(r.node_id, by_claim, standing, runtimes)
                if q is None:
                    continue
                if claims[q.claim_id].node_type.value in without:
                    continue
                text = self._text(q, claims[q.claim_id])
                key = " ".join(text.lower().split()).rstrip(".!")
                if key in seen or q.claim_id in seen:
                    continue
                seen |= {key, q.claim_id}
                node = claims[q.claim_id]
                same = q.claim_id == r.node_id and text == node.content
                clean = same and telling_off(r.label, None, self.assistant_names) is None
                fact = self._bare(r, text, r.label if clean else text[:200])
                if not same:
                    fact.node_id, fact.node_type = node.node_id, node.node_type.value
                    fact.origin_runtime = q.runtime
                    fact.origin_source, fact.project_key = node.origin_source, node.project_key
                    fact.recorded_at = q.said_at.isoformat() if q.said_at else None
                    fact.recorded_at_source = q.said_at_source
                out.append(fact)
        return out[:top_n]

    @staticmethod
    def _bare(r, text: str, label: str):
        # The path names the nodes recall walked through, and metadata can say
        # what a claim replaced.
        return replace(r, content=text, label=label, path=[], metadata={},
                       tensions=[], observation=None)

    def _current(self, claim_id: str, by_claim, standing, runtimes) -> Optional[Quote]:
        def usable(quotes):
            return [q for q in quotes if standing[id(q)].status == CURRENT
                    and (runtimes is None or q.runtime in runtimes)]
        own = by_claim.get(claim_id, [])
        found = usable(own)
        if found:
            return max(found, key=lambda q: (q.own, *_newest(q)))
        # Held back. What took its place, or the same said cleanly.
        instead = [o for q in own for o in standing[id(q)].because
                   if standing[id(q)].status == SUPERSEDED]
        for q in own:
            if standing[id(q)].status == REPRIMAND:
                instead += [o for quotes in by_claim.values() for o in quotes
                            if o.means.words and not o.means.positive
                            and o.means.words <= self._rebukes[id(q)]]
        found = usable(instead)
        return max(found, key=lambda q: (bool(q.person), *_newest(q))) if found else None

    def review(self, ids: Iterable[str]) -> Dict[str, Dict]:
        """{claim id: how it stands and why}, for the owner."""
        ids = list(ids)
        quotes, standing = self.weigh(ids)
        order = (CURRENT, UNSETTLED, SUPERSEDED, REPRIMAND)
        out: Dict[str, Dict] = {}
        for q in quotes:
            if q.claim_id in ids:
                s = standing[id(q)]
                had = out.get(q.claim_id)
                if had is None or order.index(s.status) < order.index(had["status"]):
                    out[q.claim_id] = s.to_dict()
        return out

    def lead_again(self, going: Iterable[str]) -> List[Dict]:
        """What the claims ``going`` had corrected, and nothing else has: it
        would be current again without them. One row for each statement, with
        the person's newest wording of it."""
        going = set(going)
        quotes, standing = self.weigh(going)
        rows: Dict[tuple, List[Quote]] = {}
        for q in quotes:
            s = standing[id(q)]
            if (s.status == SUPERSEDED and q.claim_id not in going
                    and {o.claim_id for o in s.because} <= going):
                rows.setdefault(q.means.key, []).append(q)
        return sorted(({
            "statement": max(qs, key=_newest).text,
            "conversations": len({q.conversation for q in qs}),
            "claim_ids": sorted({q.claim_id for q in qs}),
            "wordings": sorted({q.text for q in qs}),
        } for qs in rows.values()), key=lambda r: (-r["conversations"], r["statement"]))
