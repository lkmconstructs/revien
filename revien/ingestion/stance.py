"""Do two claims say the same thing, or only talk about the same thing?

A claim's label is often no more than its topic: "I love dark roast" and "I
don't like dark roast" are both labelled "dark roast". Dedup and the extractors
ask here before they take two claims for one. Whatever is not plainly the same
stays apart: a duplicate can be merged later, and a claim that was swallowed is
gone.

Plain word lists, no model, English only. Not a reading of the sentence:
``observations.meaning`` is that.
"""

import re
import unicodedata
from typing import List, Optional

from revien.graph.normalize import normalize_label
from revien.graph.schema import NodeType

#: Node types that say something. An entity or a topic is a name: "Redis" is
#: Redis, whatever is said about it.
CLAIM_TYPES = frozenset({
    NodeType.DECISION, NodeType.FACT, NodeType.PREFERENCE, NodeType.EVENT,
    NodeType.ACTION,
})

# ── which way it points ───────────────────────────────────────────────────

_NEGATIVE = re.compile(
    r"\b(?:no longer|not|never|no|none|nothing|nobody|neither|nor|cannot|without"
    r"|dont|cant|wont|doesnt|didnt|isnt|wasnt"
    r"|hat(?:e|es|ed|ing)|dislik(?:e|es|ed|ing)|avoid(?:s|ed|ing)?"
    r"|(?:detest|loath|despis)e?(?:s|d|ed|ing)?|allergic"
    r"|stop(?:s|ped|ping)?|quit|gave up|given up|refuse[sd]?|used to"
    r"|against|instead of|rather than|hardly|rarely|seldom)\b"
    r"|\b[a-z]+n't\b", re.IGNORECASE)
#: What a negative may be exchanged for. Nothing else is: "don't mind",
#: "used to love" and "rarely drinks" each say something of their own.
_SAME_NO = {
    **dict.fromkeys(("not like", "not love", "not enjoy", "not stand", "hate",
                     "dislike", "detest", "loathe", "despise"), "dislike"),
    "avoid": "not use",
}
_VERBS = {w: verb for verb, forms in {
    "not": "never cannot", "like": "likes liked liking", "love": "loves loved loving",
    "enjoy": "enjoys enjoyed enjoying", "use": "uses used using",
    "want": "wants wanted wanting", "drink": "drinks drank drinking",
    "eat": "eats ate eating", "buy": "buys bought buying",
    "hate": "hates hated hating", "dislike": "dislikes disliked disliking",
    "detest": "detests detested", "loathe": "loathes loathed", "despise": "despises despised",
    "avoid": "avoids avoided avoiding", "stop": "stops stopped stopping",
}.items() for w in forms.split()}
#: Words between the no and its verb that change nothing.
_WEAK = {"a", "an", "the", "my", "our", "really", "actually", "even", "ever",
         "particularly", "just", "very", "that", "much"}
#: Negative in form only: "don't forget to" is "remember to", "who
#: doesn't love it" is love.
_HARMLESS = re.compile(
    r"\b(?:(?:do not|don't|dont|never) (?:forget|hesitate)|(?:can't|cannot|can not) wait"
    r"|who (?:doesn't|wouldn't)|not (?:only|just)|no (?:doubt|problem))\b", re.IGNORECASE)
_AVERSE = re.compile(
    r"\b(?:hat(?:e|es|ed|ing)|dislik(?:e|es|ed|ing)|avoid(?:s|ed|ing)?"
    r"|(?:detest|loath|despis)e?(?:s|d|ed|ing)?|(?:can't|cannot|can not) stand)\b", re.IGNORECASE)
_FOND = re.compile(
    r"\b(?:lov(?:e|es|ed|ing)|lik(?:e|es|ed|ing)|enjoy(?:s|ed|ing)?"
    r"|prefer(?:s|red)?|adore[sd]?|always)\b", re.IGNORECASE)
_SENTENCE_END = re.compile(r"[.!?;]\s|\n")
#: Where the clause around a label stops. ", which the user hates" is still it.
_CLAUSE_END = re.compile(
    r"[.!?;](?:\s|$)|\n|,(?!\s*(?:which|that|who|something)\b)"
    r"|\s(?:and|but|because|although|though|while)\s", re.IGNORECASE)


def _plain(text: str) -> str:
    return (text or "").replace("\u2019", "'")


def negatives(text: str) -> int:
    """How many words in ``text`` turn it round."""
    return len(_NEGATIVE.findall(_HARMLESS.sub(" ", _plain(text))))


def _refusal(lead: str) -> str:
    """What the words before the topic say no with, from the first negative
    on: "I really don't like" and "hates" are both "dislike", "I don't mind"
    is "not mind". Empty when they say no such thing."""
    lead = _HARMLESS.sub(" ", _plain(lead)).lower()
    first = _NEGATIVE.search(lead)
    if first is None:
        return ""
    words = re.sub(r"\b(?:[a-z]+n't|(?:do|ca|wo|does|did|is|was)nt)\b", "not",
                   lead[first.start():])
    said = [_VERBS.get(w, w) for w in re.findall(r"[^\W_]+", words) if w not in _WEAK]
    if said[0] == "avoid" and len(said) > 1:
        said[0] = "not"  # "avoid drinking" is "never drink"
    return _SAME_NO.get(" ".join(said), " ".join(said))


# ── about whom, or what ───────────────────────────────────────────────────

_WHO = re.compile(
    r"\s*(?:(?:my|our|his|her|their|your) (\w+)|(he|she|they|you)\b"
    # a name only where it plainly is one: "Maria doesn't ..."
    r"|(?-i:([A-Z][a-z]+)) (?=(?:does|did|has|had|is|was|could|would)(?:n't| not)\b|never\b))",
    re.IGNORECASE)
#: The nouns the extractor's fact patterns read a value of, and leave out of
#: the label: "the server is down", "the database is down".
_THING = re.compile(
    r"\b(server|database|backend|frontend|api|service|port) (?:is|runs|uses)\b",
    re.IGNORECASE)


def _about(lead: str) -> Optional[str]:
    thing = _THING.search(lead)
    if thing:
        return thing.group(1).lower()
    who = _WHO.match(lead)
    if who and not re.match(r"(?:plan|approach|decision|choice)$", who.group(who.lastindex)):
        return who.group(who.lastindex).lower()
    return None


def way(label: str, content: str) -> tuple:
    """What a claim says of its topic, for comparing with another claim about
    that topic: two that differ here are not the same claim.

    The words that lead up to the label carry the verb. Where they say no, it
    counts what they say no to (_refusal). Whatever else in the label's
    sentence holds a negative is compared word for word, since it can turn the
    claim round ("dark roast is not to my taste") or only narrow it ("likes
    dark roast without sugar"), and no word list tells which. Detail in a later
    clause ("..., but not in the evening") is left out, and so is the label:
    both claims have that."""
    label, content = _plain(label), _plain(content)
    at = content.lower().find(label.lower()) if label else -1
    aside = tail = ""
    if at < 0:
        # A label that points somewhere by itself needs no content for it.
        lead = "" if negatives(label) else content
    else:
        start = cut = 0
        for end in _SENTENCE_END.finditer(content, 0, at):
            start = cut = end.end()
        for end in _CLAUSE_END.finditer(content, start, at):
            cut = end.end()
        aside, lead = content[start:cut], content[cut:at]
        end = _CLAUSE_END.search(content, at + len(label))
        tail = content[at + len(label):end.start() if end else len(content)]
    return (_refusal(lead), _about(lead),
            *(normalize_label(part) if negatives(part) else "" for part in (aside, tail)))


def clash(a: str, b: str) -> bool:
    """For two sentences in different words, where counting says little: is
    one plainly for and the other plainly against?"""
    def leans(text: str) -> int:
        text = _plain(text)
        if _AVERSE.search(text):
            return 0 if negatives(text) > 1 else -1
        return 1 if _FOND.search(text) and not negatives(text) else 0
    return leans(a) * leans(b) < 0


# ── the same words, spelled differently ───────────────────────────────────

_FILLER = {
    "a", "an", "the", "my", "our", "really", "very", "just", "also",
    # "Hey Dana" and "Wow Dana", which the extractor takes for names: one Dana
    "hey", "hi", "hello", "bye", "oh", "wow", "aww", "yeah", "yep", "yes", "ok",
    "okay", "thanks", "woohoo",
}
#: One name with two spellings that no rule here would join.
_SPELLINGS = {"postgresql": "postgres"}


def _bare(text: str) -> str:
    """Accents off: "creme brulee"."""
    return "".join(c for c in unicodedata.normalize("NFKD", text or "")
                   if not unicodedata.combining(c))


def same_script(a: str, b: str) -> bool:
    """normalize_label keeps a-z and 0-9 only, so two labels in Cyrillic or
    Japanese both come out empty, and equal. Are the letters it drops the
    same too?"""
    def dropped(text: str) -> List[str]:
        return re.findall(r"[^\W_a-z0-9]+", _bare(text).lower())
    return dropped(a) == dropped(b)


def _same_word(a: str, b: str) -> bool:
    a, b = _SPELLINGS.get(a, a), _SPELLINGS.get(b, b)
    if a == b:
        return True
    if any(c.isdigit() for c in a + b):
        return False  # port 8080 is not port 8081
    short, long = sorted((a, b), key=len)
    if len(short) > 2 and (long in (short + "s", short + "es")
                           or short[-1] == "y" and long == short[:-1] + "ies"):
        return True
    # Slips of the hand that seldom make another word: a letter doubled or
    # not ("tensse"), two letters swapped ("raost"). Any other one-letter
    # difference may be another word: roast and toast, oat and goat.
    if len(short) < 5:
        return False
    if re.sub(r"(.)\1", r"\1", a) == re.sub(r"(.)\1", r"\1", b):
        return True
    diff = [i for i in range(len(short)) if a[i] != b[i]] if len(a) == len(b) else []
    return (len(diff) == 2 and diff[1] == diff[0] + 1
            and a[diff[0]] == b[diff[1]] and a[diff[1]] == b[diff[0]])


def same_wording(a: str, b: str) -> bool:
    """Are two labels the same words, give or take spelling, a plural and an
    article? "oat milk" and "soy milk" are three letters apart, and two
    things."""
    if not same_script(a, b):
        return False
    a, b = normalize_label(_bare(a)), normalize_label(_bare(b))
    if a.replace(" ", "") == b.replace(" ", ""):
        return True
    ours = [w for w in a.split() if w not in _FILLER]
    theirs = [w for w in b.split() if w not in _FILLER]
    return (bool(ours) and len(ours) == len(theirs)
            and all(map(_same_word, ours, theirs)))
