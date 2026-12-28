"""Observations: repeated memories, answered with the person's own words.

An observation is a stored group of claims (graph/observation_store.py).
Everything it says is worked out here each time it is read: the statement is a
sentence the person said, the count is how many separate conversations they
said it in, and what they said against it comes along. No sentence is written,
by a model or by this module, and none is stored. What it all means is for the
model that reads it.

Only the person's own words are evidence. An assistant repeating something, a
speaker nobody recorded (``said``, graph/spoken_store.py) and a source whose
ownership is not proven support nothing.

When two things they said disagree (docs/OBSERVATIONS.md):

* a CORRECTION says that something changed ("not any more", "I stopped", "I
  used to"). A newer one takes the lead, and what it corrects stops counting;
* a bare CONTRADICTION ("I hate coffee") settles nothing, however recent. Both
  sides are shown, marked contested;
* an EXCEPTION carries a qualifier the statement does not ("when I'm sick").
  It is listed beside the statement, and is not against it.
"""

import os
import re
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Dict, FrozenSet, Iterable, List, Optional, Set, Tuple

from revien.fact_change import _dim, _value, detect_change
from revien.graph.schema import EdgeType, Node, NodeType
from revien.graph.units import is_unproven

#: Conversations a statement needs behind it (REVIEN_OBSERVATION_FLOOR).
DEFAULT_FLOOR = 2
#: A longer stretch is a message, not a statement.
MAX_QUOTE = 400
#: How many of the other statements of a group are shown.
MAX_SHOWN = 5
#: Dates that say when the words were said, and so can order two statements.
_SAID_AT = ("content", "capture")
_NOT_CLAIMS = (NodeType.CONTEXT, NodeType.ENTITY, NodeType.TOPIC, NodeType.SKILL,
               # "I'll let you know" said ten times says nothing about anyone.
               NodeType.ACTION)


def floor_from_env() -> int:
    try:
        return max(1, int(os.environ.get("REVIEN_OBSERVATION_FLOOR", "")))
    except ValueError:
        return DEFAULT_FLOOR


# ── what a sentence says ──────────────────────────────────────────────────
# Enough to tell "the same thing" from "something else", and no more. Where a
# sentence is not plain, it is marked unclear: shown, never counted.

_NEGATIVE = re.compile(
    r"\b(?:not|never|no longer|nobody|hate[ds]?|dislike[ds]?|avoid(?:ed)?|stopped"
    r"|quit|gave up|given up|gone off|went off|can ?not|[a-z]+n't|dont|cant)\b")
#: Negative in form only, or a negation of a negation.
_TWISTED = re.compile(
    r"\b(?:(?:can't|cannot|can not) (?:live|do|go|get enough|wait|believe|thank)|don't mind"
    r"|couldn't (?:agree|be (?:more|happier|prouder))"
    r"|not only|not just|not bad|never (?:tire|get tired|say no)"
    r"|(?:[a-z]+n't|not|never|no longer|stopped) (?:\w+ )?(?:hat|dislik|avoid)(?:e|ed|ing)?"
    # ... or a change that did not happen
    r"|(?:[a-z]+n't|not|never|almost|nearly) (?:\w+ )?(?:stopped|quit|given up|gave up|gone off)"
    r"|(?:i|we) (?:thought|wish|pretend(?:ed)?)|(?:just )?(?:kidding|joking))\b")
#: The words of someone telling you that something has changed.
_CHANGED = re.compile(
    r"\b(?:any ?more|no longer|stopped|quit|gave up|given up|gone off|went off"
    r"|(?<!i'm )(?<!am )(?<!get )(?<!got )used to|changed my mind|switched (?:to|from|over)|moved (?:to|from|away|out)"
    r"|not these days)\b")
#: "I used to like it", not "I'm used to it".
_USED_TO = re.compile(r"(?<!\bi'm )(?<!\bam )(?<!\bget )(?<!\bgot )\bused to\b")
_CLAUSES = re.compile(
    r"(?:[,;]|\s-)?\s+(?:but|however|although|though|whereas|yet)\s+|;\s+"
    r"|,?\s+and\s+(?=(?:i|we|my|it)\b)")
_LEADING = re.compile(
    r"^(?:(?:in|on|at|during|before|after|when(?:ever)?|while|if|unless|for|with"
    r"|without|since|until|from|sometimes|most|some)\b[^,]*),\s*")
_TRAILING = re.compile(
    r"\s(?:in|on|at|during|before|after|when(?:ever)?|while|if|unless|except|only"
    r"|for|with|without|since|until|from|over|instead|than|because|as|by)\b.*$")
_PREPOSITION = re.compile(
    r"(?:in|on|at|during|before|after|when|whenever|while|if|unless|for|with"
    r"|without|since|until|sometimes|most)\b")
#: Qualifiers that are one word, wherever they stand.
_OFTEN = {"usually", "mostly", "often", "sometimes", "rarely", "occasionally",
          "only"}
_SELF = re.compile(r"\b(?:i|i'm|i've|i'd|i'll|we|we're|we've|me)\b")
_STANCE = {
    "like", "love", "enjoy", "prefer", "adore", "hate", "dislike", "avoid",
    "stand", "want", "use", "using", "used", "stop", "stopped", "quit", "gave",
    "give", "given", "gone", "went", "drink", "eat", "buy", "fan", "loved",
    "liked", "enjoyed", "preferred", "hated", "drinking", "eating", "buying",
    "decide", "decided", "going", "go",
}
_EMPTY = {
    "a", "an", "the", "i", "i'm", "i've", "i'd", "i'll", "we", "we're", "we've",
    "me", "my", "our", "is", "are", "was", "were", "am", "be", "been", "do",
    "does", "did", "have", "has", "had", "to", "of", "and", "or", "it", "its",
    "this", "that", "these", "those", "not", "no", "any", "more", "anymore",
    "longer", "now", "days", "still", "just", "really", "actually", "very", "so",
    "honestly", "well", "yeah", "oh", "please", "up", "off", "ever", "again",
    "too", "also", "always", "never", "can", "will", "would", "what", "much", "lot", "lots", "all",
    "keep", "see", "let", "get", "make", "take", "know", "think", "feel", "try",
    "need", "definitely", "something", "thing", "things", "good", "great",
    "dont", "cant", "cannot", "you", "your", "there", "here", "in", "on", "at",
}
_WORDS = re.compile(r"[^\W_]+(?:'[^\W_]+)?")


def _in_order(text: str) -> List[str]:
    out = []
    for w in _WORDS.findall(text):
        if w in _EMPTY or w in _STANCE or w.endswith("n't"):
            continue
        if len(w) > 3 and w.endswith("s") and w[-2] not in "sui'":
            w = w[:-1]  # "roasts" is "roast"; "class", "bus", "tennis" stay
        if w not in _STANCE:
            out.append(w)
    return out


def _words(text: str) -> FrozenSet[str]:
    return frozenset(_in_order(text))


@dataclass(frozen=True)
class Meaning:
    """What a sentence says, coarsely: about whom, which things, for or
    against, and with which qualifier."""
    subject: str
    words: FrozenSet[str]
    positive: bool
    qualifier: FrozenSet[str]
    changed: bool = False   # it says that something is different now
    unclear: bool = False   # shown, never counted, corrects nothing
    topic: Optional[str] = None  # something with one value at a time (a home)
    thing: str = ""         # the last word, which says what kind of thing it is

    @property
    def key(self) -> tuple:
        return (self.subject, self.words, self.positive, self.qualifier,
                self.unclear)


def meaning(sentence: str) -> Meaning:
    text = " ".join(sentence.replace("\u2019", "'").lower().split()).rstrip(".!")
    changed = bool(_CHANGED.search(text))
    parts = [p for p in _CLAUSES.split(text) if p and p.strip()]
    unclear = bool(_TWISTED.search(text))
    if len(parts) > 1 and (changed or len(
            {bool(_NEGATIVE.search(p)) for p in parts}) > 1):
        unclear = True  # "I love it, but not the dark one"
    said = parts[0] if parts else text
    positive = not _NEGATIVE.search(said)
    if _USED_TO.search(said):
        positive = not positive  # what used to be so is not so now
    qualifier: Set[str] = set()
    lead = _LEADING.match(said)
    if lead:
        qualifier |= _words(lead.group(0)) | {lead.group(0).split()[0]}
        said = said[lead.end():]
    first = _SELF.search(said)
    if first and _PREPOSITION.match(said):
        # "in the morning i like ...", with no comma to stop at
        head = said[:first.start()]
        qualifier |= _words(head) | {head.split()[0]}
        said = said[first.start():]
    core = " ".join(_USED_TO.sub(" ", re.sub(r"\bany ?more\b", " ", said)).split())
    tail = _TRAILING.search(core)
    if tail and _words(core[:tail.start()]):
        kept = tail.group(0)
        if not re.fullmatch(r"\s(?:at|in|by|for) all", kept):
            qualifier |= _words(kept) | {kept.split()[0]}
        core = core[:tail.start()]
    ordered = [w for w in _in_order(core) if w not in _OFTEN]
    words = frozenset(ordered)
    often = _words(core) & _OFTEN
    subject = "self"
    if first is None and not re.match(
            r"(?:really |absolutely |always |never |just )*(?:love|like|prefer|hate"
            r"|enjoy|dislike|use|avoid|don't|can't|no longer|stopped)\b", core.strip()):
        head = _WORDS.findall(core)
        # "my kids love ...", "Anna prefers ...": somebody else
        subject = " ".join(head[:2] if head[:1] in (["my"], ["our"], ["the"])
                           else head[:1])
    return Meaning(subject, words, positive,
                   frozenset(qualifier | often), changed, unclear or not words,
                   _dim(sentence), ordered[-1] if ordered else "")


def _within(narrow: Meaning, wide: Meaning) -> bool:
    """Is one thing a kind of the other? Dark roast coffee is coffee. Coffee
    cake is not, though it has the word: the last word says what it is."""
    return narrow.words == wide.words or (
        narrow.words > wide.words and narrow.thing == wide.thing)


def supports(q: Meaning, s: Meaning) -> bool:
    """Does saying ``q`` say at least as much as ``s``? Liking dark roast
    coffee is liking coffee; not liking coffee is not liking dark roast
    coffee. Neither works the other way round, and a different qualifier is a
    different statement."""
    if (q.unclear or s.unclear or q.subject != s.subject
            or q.positive != s.positive or q.qualifier != s.qualifier):
        return False
    return _within(q, s) if s.positive else _within(s, q)


# ── quotes ────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class Quote:
    """One sentence the person said, read from the stored conversation."""
    text: str
    claim_id: str
    context_id: str
    conversation: str
    said_at: Optional[datetime]
    place: int
    live: bool
    means: Meaning = field(compare=False)
    said_at_source: Optional[str] = None
    own: bool = False  # these are the words the claim itself is stored with
    person: Optional[bool] = True  # who said it: False a model, None unknown
    runtime: Optional[str] = None

    def before(self, other: "Quote") -> Optional[bool]:
        """Was this said before ``other``? None when nothing tells. Inside
        one stored text the order of the words does. Between two, only the
        time they were said does, and only from different conversations: a
        long session has one date for all of it."""
        if self.context_id == other.context_id:
            return self.place < other.place
        if self.said_at is None or other.said_at is None \
                or self.said_at == other.said_at:
            return None
        return self.said_at < other.said_at

    def to_dict(self) -> Dict:
        return {"quote": self.text, "claim_id": self.claim_id,
                "context_id": self.context_id,
                "said_at": self.said_at.isoformat() if self.said_at else None}


def _opposed(q: Quote, s: Quote, marked: Set[FrozenSet[str]]) -> bool:
    """Do these two disagree? Opposite about the same thing with the same
    qualifier, a different value for something that has one (where you live),
    or an edge that already says so."""
    a, b = q.means, s.means
    if frozenset((q.claim_id, s.claim_id)) in marked and q.claim_id != s.claim_id:
        return True
    if a.subject != b.subject:
        return False
    if a.positive != b.positive:
        yes, no = (a, b) if a.positive else (b, a)
        return (a.qualifier == b.qualifier and bool(no.words)
                and _within(yes, no))
    if a.topic is None or a.topic != b.topic or a.unclear or b.unclear:
        return False
    old, new = (s, q) if a.changed or not b.changed else (q, s)
    return detect_change(old.text, new.text)[1] and (
        new.means.changed or bool(_value(old.text, a.topic)
                                  and _value(new.text, a.topic)))


@dataclass
class Observation:
    """What a group of claims says right now."""
    observation_id: str
    statement: Quote
    evidence: List[Quote]          # one per conversation, newest first
    corrected: List[Quote]         # said before a correction, no longer counted
    against: List[Quote]           # says otherwise, and nothing settles it
    also: List[Tuple[Quote, int]]  # other statements, each with its own count
    uncounted: Dict[str, int]      # claims not from the person, by reason
    floor: int = DEFAULT_FLOOR
    quotes: List[Quote] = field(default_factory=list)  # all that was weighed

    @property
    def count(self) -> int:
        return len(self.evidence)

    @property
    def contested(self) -> bool:
        return bool(self.against)

    @property
    def otherwise(self) -> List[str]:
        """The same said with other or more words, the claims' own first."""
        texts = dict.fromkeys(q.text for q in sorted(
            self.evidence, key=lambda q: not q.own))
        texts.pop(self.statement.text, None)
        return list(texts)[:MAX_SHOWN]

    @property
    def claim_ids(self) -> Set[str]:
        """The claims a result with this text() may stand for: those whose
        own words it shows. A claim it has no room for keeps its own place in
        recall. Where a claim's own words are archived, any of its quotes do."""
        shown = {self.statement.text, *self.otherwise,
                 *(q.text for q in [*self.corrected, *self.against,
                                    *(q for q, _ in self.also)])}
        own = {q.claim_id for q in self.quotes if q.own}
        return {q.claim_id for q in self.quotes
                if q.text in shown and (q.own or q.claim_id not in own)}

    def needed(self) -> Set[str]:
        """The claims and conversations this cannot do without: its statement,
        evidence from as many conversations as it takes to stand, and one
        quote of each thing said against it. Not every repetition."""
        keep, seen = [self.statement], {self.statement.conversation}
        for q in [*self.evidence, *self.corrected]:
            if len(seen) >= self.floor:
                break
            if q.conversation not in seen:
                keep.append(q)
                seen.add(q.conversation)
        keep += {q.means.key: q for q in reversed(self.against)}.values()
        return {i for q in keep for i in (q.claim_id, q.context_id)}

    def text(self) -> str:
        """For a reader that takes only text: their words, our labels."""
        lines = [self.statement.text]
        for label, texts in (
                ("In other words", self.otherwise),
                ("Said before that", [q.text for q in self.corrected]),
                ("Also said, and it disagrees", [q.text for q in self.against]),
                ("Also said", [q.text for q, _ in self.also])):
            if texts:
                lines.append(f"{label}: " + " / ".join(dict.fromkeys(texts)))
        return "\n".join(lines)

    def to_dict(self, count: bool = True) -> Dict:
        """``count=False`` leaves every number out: a reading model gets the
        words, and is not invited to take frequency for truth."""
        out = {
            "observation_id": self.observation_id,
            "statement": self.statement.text,
            "contested": self.contested,
            "evidence": [q.to_dict() for q in self.evidence],
            "corrected": [q.to_dict() for q in self.corrected],
            "against": [q.to_dict() for q in self.against],
            "also_said": [{**q.to_dict(), **({"count": n} if count else {})}
                          for q, n in self.also],
        }
        if count:
            out["count"] = self.count
            out["uncounted"] = dict(self.uncounted)
        return out


def _newest(q: Quote) -> tuple:
    return (q.said_at is not None, q.said_at or datetime.min.replace(
        tzinfo=timezone.utc), q.place, q.text)


def _one_each(quotes: Iterable[Quote]) -> List[Quote]:
    """The newest quote of each conversation, newest first."""
    best: Dict[str, Quote] = {}
    for q in sorted(quotes, key=_newest):
        best[q.conversation] = q
    return sorted(best.values(), key=_newest, reverse=True)


def weigh(quotes: List[Quote], floor: int,
          marked: Set[FrozenSet[str]] = frozenset(),
          observation_id: str = "",
          uncounted: Optional[Dict[str, int]] = None) -> Optional[Observation]:
    """What these quotes say together, or None when nothing among them was
    said in ``floor`` separate conversations."""
    by_key: Dict[tuple, List[Quote]] = {}
    for q in quotes:
        by_key.setdefault(q.means.key, []).append(q)
    best = None
    for key, own in by_key.items():
        lead = max(own, key=_newest)
        agree = [q for q in quotes if supports(q.means, lead.means)]
        other = [q for q in quotes if _opposed(q, lead, marked)]
        # A newer correction ends what was said before it. A newer bare
        # contradiction does not: recency alone is not a change of mind.
        ended = [q for q in agree if any(
            o.means.changed and not o.means.unclear and q.before(o)
            for o in other)]
        standing = [q for q in agree if q not in ended]
        # ... and what this statement itself corrects stands no longer.
        beaten = [o for o in other if any(
            q.means.changed and o.before(q) for q in standing)]
        weight = len({q.conversation for q in standing + beaten})
        rank = (weight, len(_one_each(standing)), *_newest(lead))
        if standing and (best is None or rank > best[0]):
            best = (rank, lead, standing, ended, beaten, other)
    if best is None or best[0][0] < floor:
        return None
    _, lead, standing, ended, beaten, other = best
    if lead not in standing:
        lead = max((q for q in standing if q.means.key == lead.means.key),
                   key=_newest, default=max(standing, key=_newest))
    against = [o for o in other if o not in beaten]
    used = {id(q) for q in [*standing, *ended, *other]}
    also: Dict[tuple, List[Quote]] = {}
    for q in quotes:
        if id(q) not in used:
            also.setdefault(q.means.key + ((q.text,) if q.means.unclear else ()),
                            []).append(q)
    rows = [(max(qs, key=_newest), len({q.conversation for q in qs}))
            for qs in also.values()]
    rows.sort(key=lambda r: (r[1], *_newest(r[0])), reverse=True)
    return Observation(
        observation_id=observation_id, statement=lead,
        evidence=_one_each(standing),
        corrected=_one_each([*beaten, *ended])[:MAX_SHOWN],
        against=_one_each(against)[:MAX_SHOWN], also=rows[:MAX_SHOWN],
        uncounted=uncounted or {}, floor=floor, quotes=quotes)


# ── reading and forming them ──────────────────────────────────────────────

@dataclass
class ObserveReport:
    """What a pass did. Ids and counts, and each statement in its own words."""
    formed: List[str] = field(default_factory=list)
    changed: List[str] = field(default_factory=list)
    dissolved: List[str] = field(default_factory=list)
    claims_read: int = 0
    #: Claims that could support nothing, by reason.
    not_the_person: Dict[str, int] = field(default_factory=dict)
    sample: List[Dict] = field(default_factory=list)

    def to_dict(self) -> Dict:
        return {"ran": True, "formed": self.formed, "changed": self.changed,
                "dissolved": self.dissolved, "claims_read": self.claims_read,
                "not_the_person": self.not_the_person, "sample": self.sample}


class Observer:
    def __init__(self, store, semantic=None, floor: Optional[int] = None):
        self.store = store
        self.semantic = semantic
        self.floor = floor if floor is not None else floor_from_env()

    # ── evidence ──────────────────────────────────────────

    def _alias(self):
        """A function that writes every name joined by ``alias_of`` one way,
        so "NYC" and "New York City" are the same word."""
        name: Dict[str, str] = {}

        def root(x):
            while name.get(x, x) != x:
                x = name[x]
            return x
        for p in self.store.list_alias_pairs():
            a, b = sorted((root(p["a"]["label"].lower()), root(p["b"]["label"].lower())))
            name[b] = a
        if not name:
            return lambda text: text
        rx = re.compile(r"\b(?:%s)\b" % "|".join(
            re.escape(n) for n in sorted(name, key=len, reverse=True)), re.I)
        return lambda text: rx.sub(lambda m: root(m.group(0).lower()), text)

    def quotes(self, claims: Dict[str, Node], alias=None,
               runtimes: Optional[List[str]] = None,
               ) -> Tuple[List[Quote], Dict[str, int]]:
        """Every sentence the person said behind these claims, and how many
        of the claims have none, by reason."""
        said = self.store.said_bulk(claims)
        contexts = self.store.get_nodes_bulk(
            {r["context_id"] for rows in said.values() for r in rows})
        owners = self.store.get_provenance_bulk([*claims, *contexts])
        alias = alias or self._alias()
        out: List[Quote] = []
        uncounted: Dict[str, int] = {}
        for cid, rows in said.items():
            claim, reason, found = claims[cid], "unknown_speaker", False
            for r in rows:
                ctx = contexts.get(r["context_id"])
                if ctx is None or (runtimes is not None
                                   and ctx.origin_runtime not in runtimes):
                    continue
                if r["speaker"] != "user":
                    reason = "assistant"
                    continue
                # The conversation has to be one that vouches for the claim,
                # by a record made when it was written.
                units = {p["unit_id"] for p in owners[ctx.node_id]
                         if not is_unproven(p["unit_id"])}
                if not units & {p["unit_id"] for p in owners[cid]}:
                    reason = "unproven"
                    continue
                if r["from_char"] is None:
                    reason = "quote_gone"
                    continue
                text = " ".join(ctx.content[r["from_char"]:r["to_char"]].split())
                if not text or len(text) > MAX_QUOTE or text.endswith("?"):
                    reason = "not_a_statement"
                    continue
                source = (ctx.metadata or {}).get("recorded_at_source")
                at = ctx.recorded_at if source in _SAID_AT else None
                if at is not None and at.tzinfo is None:
                    at = at.replace(tzinfo=timezone.utc)
                found = True
                out.append(Quote(
                    text=text, claim_id=cid, context_id=ctx.node_id,
                    conversation=ctx.session_key or min(units), said_at=at,
                    place=r["from_char"], means=meaning(alias(text)),
                    live=(ctx.invalidated_at is None
                          and claim.invalidated_at is None),
                    said_at_source=source if at is not None else None,
                    own=" ".join(claim.content.split()) in text,
                    runtime=ctx.origin_runtime))
            if not found:
                uncounted[reason] = uncounted.get(reason, 0) + 1
        return out, uncounted

    def _marked(self, claim_ids: Iterable[str]) -> Set[FrozenSet[str]]:
        """Pairs of these claims that an edge says disagree."""
        ids, out = set(claim_ids), set()
        for cid in ids:
            for e in self.store.get_edges_for_node(cid):
                if e.edge_type in (EdgeType.CONFLICTS_WITH, EdgeType.CONTRADICTS) \
                        and e.invalidated_at is None \
                        and {e.source_node_id, e.target_node_id} <= ids:
                    out.add(frozenset((e.source_node_id, e.target_node_id)))
        return out

    # ── reading ───────────────────────────────────────────

    def read(self, observation_id: str, claim_ids: Iterable[str],
             runtimes: Optional[List[str]] = None, alias=None,
             ) -> Optional[Observation]:
        """What this group says now, or None while too little stands."""
        claims = {i: n for i, n in self.store.get_nodes_bulk(claim_ids).items() if n}
        quotes, uncounted = self.quotes(claims, alias, runtimes)
        return weigh([q for q in quotes if q.live], self.floor,
                     self._marked(claims), observation_id, uncounted)

    def list(self) -> List[Observation]:
        alias = self._alias()
        found = [self.read(o["observation_id"], o["claim_ids"], alias=alias)
                 for o in self.store.list_observations() if not o["dismissed_at"]]
        return sorted((o for o in found if o),
                      key=lambda o: (-o.count, o.statement.text))

    # ── the pass ──────────────────────────────────────────

    def _groups(self, claims: Dict[str, Node], quotes: List[Quote]) -> List[Set[str]]:
        """Claims that belong together: the same kind, about the same person
        or thing, where one says at least as much as the other. With the
        semantic layer on, close paraphrases join too; they are shown beside
        the statement and never counted for it, because weigh() counts by the
        words and knows nothing of this."""
        by_key: Dict[tuple, List[Quote]] = {}
        index: Dict[tuple, Set[tuple]] = {}
        topics: Dict[str, List[Quote]] = {}
        for q in quotes:
            if not q.means.words:
                continue
            if q.means.topic is not None:
                topics.setdefault(q.means.topic, []).append(q)
            kind = claims[q.claim_id].node_type.value
            key = (kind, *q.means.key)
            by_key.setdefault(key, []).append(q)
            for w in q.means.words:
                index.setdefault((kind, q.means.subject, w), set()).add(key)

        def near(key):
            kind, subject, words = key[:3]
            for other in set().union(*(index[(kind, subject, w)] for w in words)):
                shared = words & other[2]
                if len(shared) == min(len(words), len(other[2])) \
                        and 3 * len(shared) >= max(len(words), len(other[2])):
                    yield other

        def weight(key):
            s = by_key[key][0].means
            return len({q.conversation for k in near(key) for q in by_key[k]
                        if supports(q.means, s)})
        order = sorted(by_key, key=lambda k: (
            -weight(k), len(k[2]), sorted(k[2]), k[3], sorted(k[4]), k[0], k[1]))
        taken: Set[str] = set()
        groups = []
        for key in order:
            if by_key[key][0].claim_id in taken:
                continue
            members = {q.claim_id for k in near(key) for q in by_key[k]}
            members |= self._close(by_key[key][0], claims, quotes)
            members |= {q.claim_id for q in topics.get(
                            by_key[key][0].means.topic, ())
                        if claims[q.claim_id].node_type.value == key[0]
                        and _opposed(q, by_key[key][0], frozenset())}
            members -= taken
            taken |= members
            groups.append(members)
        return groups

    def _close(self, q: Quote, claims: Dict[str, Node],
               quotes: List[Quote]) -> Set[str]:
        if self.semantic is None or not getattr(self.semantic, "is_enabled", False):
            return set()
        from revien.ingestion.dedup import Deduplicator
        near = {i for i, cosine in self.semantic.find_similar(q.text, top_k=20)
                if cosine >= Deduplicator.SEMANTIC_DEDUP_THRESHOLD}
        kind = claims[q.claim_id].node_type
        return {o.claim_id for o in quotes
                if o.claim_id in near and claims[o.claim_id].node_type == kind
                and o.means.subject == q.means.subject}

    def observe(self) -> ObserveReport:
        """Form, change and dissolve groups. Writes only what differs, so a
        second run on the same memory writes nothing.

        Claims that are archived or superseded are grouped as well: whether
        they count is decided when the group is read, so reviving a
        conversation needs no new pass."""
        report = ObserveReport()
        claims = {n.node_id: n for n in self.store.list_nodes(limit=999999)
                  if n.node_type not in _NOT_CLAIMS}
        report.claims_read = len(claims)
        stored = self.store.list_observations()
        apart = {c for o in stored if o["dismissed_at"] for c in o["claim_ids"]}
        quotes, report.not_the_person = self.quotes(claims)
        quotes = [q for q in quotes if q.claim_id not in apart]
        said: Dict[str, List[Quote]] = {}
        for q in quotes:
            said.setdefault(q.claim_id, []).append(q)

        old = {o["observation_id"]: set(o["claim_ids"])
               for o in stored if not o["dismissed_at"]}
        for members in self._groups(claims, quotes):
            seen = weigh([q for c in members for q in said[c]], self.floor,
                         self._marked(members))
            if seen is None:
                continue
            # The same group as before is the one it shares most claims with.
            oid = max((o for o in old if old[o] & members),
                      key=lambda o: (len(old[o] & members), o), default=None)
            if oid is None:
                oid = str(uuid.uuid4())
                report.formed.append(oid)
            elif old.pop(oid) != members:
                report.changed.append(oid)
            else:
                continue
            self.store.set_observation(oid, members)
            if len(report.sample) < 50:
                report.sample.append({
                    "observation_id": oid, "statement": seen.statement.text,
                    "count": seen.count, "contested": seen.contested})
        for oid in sorted(old):
            self.store.delete_observation(oid)
            report.dissolved.append(oid)
        return report
