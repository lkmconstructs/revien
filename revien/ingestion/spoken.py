"""Who said which words of a captured text.

A claim is only as good as its speaker: an assistant repeating "you like dark
roast" is not the person saying it. The speaker of a message is known where it
is captured and nowhere else, so the code that joins messages into one text
says who said each stretch of it, here, and the pipeline records it on the
claims it extracts (the ``said`` table, revien/graph/spoken_store.py).

An unknown speaker stays unknown. Nothing in this module, or anywhere else,
reads a speaker out of a "User:" prefix: a person can paste a transcript, and
an assistant can write one.
"""

import re
from typing import Callable, Dict, Iterable, List, Optional, Tuple

#: The person whose memory this is, and a model talking to them.
USER, ASSISTANT = "user", "assistant"
SPEAKERS = (USER, ASSISTANT)

#: (start, end, speaker): text[start:end] was said by speaker.
Stretch = Tuple[int, int, str]


def speaker_of(role: Optional[str]) -> Optional[str]:
    """The speaker a role name stands for, or None (unknown)."""
    return {"user": USER, "human": USER, "assistant": ASSISTANT,
            "ai": ASSISTANT}.get(str(role or "").strip().lower())


class Transcript(str):
    """A text that knows who said which stretch of it.

    It is an ordinary string everywhere else. Any string operation on it
    returns a plain ``str``, so a text that was changed after it was put
    together has no speakers rather than wrong ones."""

    spoken: List[Stretch]

    def __new__(cls, text: str, spoken: Iterable[Stretch] = ()):
        self = super().__new__(cls, text)
        self.spoken = checked(text, spoken)
        return self


def said_by(speaker: Optional[str], text: str) -> Transcript:
    """``text``, all of it said by ``speaker`` (None: unknown)."""
    return compose([("", text, speaker)])


def compose(pieces: Iterable[Tuple[str, str, Optional[str]]],
            sep: str = "\n") -> Transcript:
    """Join (prefix, words, speaker) pieces. The prefix ("User: ") is ours,
    not the speaker's, and a piece with speaker None is left unknown."""
    out, spoken, at = [], [], 0
    for prefix, words, speaker in pieces:
        if out:
            out.append(sep)
            at += len(sep)
        out += [prefix, words]
        start, at = at + len(prefix), at + len(prefix) + len(words)
        if speaker is not None and words:
            spoken.append((start, at, speaker))
    return Transcript("".join(out), spoken)


def checked(text: str, spoken: Iterable[Stretch]) -> List[Stretch]:
    """``spoken`` in order, or ValueError when it does not describe ``text``."""
    out: List[Stretch] = sorted((int(a), int(b), s) for a, b, s in spoken)
    end = 0
    for a, b, speaker in out:
        if speaker not in SPEAKERS:
            raise ValueError(f"speaker must be one of {SPEAKERS}, got {speaker!r}")
        if not end <= a <= b <= len(text):
            raise ValueError("spoken stretches overlap or run past the text")
        end = b
    return out


def carry(old: str, spoken: List[Stretch], new: str,
          change: Callable[[str], str]) -> List[Stretch]:
    """The speakers of ``new``, which is ``change(old)`` (words were taken
    out: a recall fence, a forgotten sentence).

    When changing every stretch by itself gives the same text, each one is
    known exactly. Otherwise a line keeps its speaker only if it is unchanged
    and every line like it had the same one; the rest becomes unknown."""
    if new == old or not spoken:
        return list(spoken) if new == old else []
    out: List[Stretch] = []
    parts: List[str] = []
    at = pos = 0
    for a, b, speaker in [*spoken, (len(old), len(old), None)]:
        for text, who in ((old[pos:a], None), (old[a:b], speaker)):
            text = change(text)
            parts.append(text)
            if who is not None and text:
                out.append((at, at + len(text), who))
            at += len(text)
        pos = b
    if "".join(parts) == new:
        return out

    owners: Dict[str, set] = {}
    at, i = 0, 0
    for line in old.split("\n"):
        end = at + len(line)
        while i < len(spoken) and spoken[i][1] <= at:
            i += 1
        held = []
        for a, b, speaker in spoken[i:]:
            if a >= end:
                break
            held.append((max(a, at) - at, min(b, end) - at, speaker))
        owners.setdefault(line, set()).add(tuple(held))
        at = end + 1
    out, at = [], 0
    for line in new.split("\n"):
        held = owners.get(line, ())
        if len(held) == 1:
            out += [(at + a, at + b, s) for a, b, s in next(iter(held)) if b > a]
        at += len(line) + 1
    return out


_FENCE_LINE = re.compile(r"^[ \t]*```", re.MULTILINE)


def _borrowed(text: str, start: int, at: int) -> bool:
    """Is ``text[at]`` inside a ``>`` quote or a fenced block of the message
    that starts at ``start``? Those are usually somebody else's words."""
    line = max(text.rfind("\n", 0, at) + 1, start)
    if text[line:at].lstrip().startswith(">") or text.startswith(">", line):
        return True
    return len(_FENCE_LINE.findall(text[start:line])) % 2 == 1


def locate(text: str, spoken: List[Stretch], wording: str) -> List[Stretch]:
    """Where ``wording`` was said, once per speaker: the sentence around its
    last mention in that speaker's own words. Empty when it is not there word
    for word (a model reworded it) or nobody is known to have said it."""
    from revien.forget.scrub import _sentence_span

    wording = (wording or "").strip()
    found: Dict[str, Stretch] = {}
    if not wording or not spoken:
        return []
    wanted = {s for _, _, s in spoken}
    i, end = len(spoken) - 1, len(text)
    while wanted - set(found):
        at = text.rfind(wording, 0, end)
        if at < 0:
            break
        end = at + len(wording) - 1
        stop = at + len(wording)
        if (at and wording[0].isalnum() and text[at - 1].isalnum()) or (
                stop < len(text) and wording[-1].isalnum() and text[stop].isalnum()):
            continue  # inside a longer word
        while i >= 0 and spoken[i][0] > at:
            i -= 1
        if i < 0:
            break
        a, b, speaker = spoken[i]
        if stop > b or speaker in found or (
                speaker == USER and _borrowed(text, a, at)):
            continue
        left, right = _sentence_span(text, at, stop)
        found[speaker] = (max(left, a), min(right, b), speaker)
    return sorted(found.values())
