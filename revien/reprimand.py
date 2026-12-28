"""Is a sentence telling the assistant off, or telling it how to behave?

Used only by facts-only recall (revien/facts.py), to leave such sentences out.
A set of English rules, so it is wrong in both directions at times. Where the
rules cannot tell, the sentence counts as one: it is held back, not lost, and
the owner's review shows it with the reason.
"""

import re
from typing import Iterable, Optional

REPRIMAND, UNSURE = "reprimand", "unsure"

#: "you" that is nobody in particular, or no address at all.
_IDLE = re.compile(
    r"\b(?:thank you(?: so much| very much)?|thanks to you|(?:as )?you know(?: what)?|you see"
    r"|if you (?:like|want|will)|how are you|did you know|would you believe|you guys?|you'd (?:love|like|laugh)"
    r"|(?:i'll |let me )?(?:show|tell|give|send) you)\b")
_LEAD = re.compile(
    r"^(?:(?:no+|nope|hey|ugh+|argh+|omg|jesus|god|oh|ok(?:ay)?|and|so|but|also|again|look|listen|seriously"
    r"|honestly|literally|for the last time|once again|yet again|please|pls|just|dude|come on|wait|hmm+|sigh)"
    r"\b[\s,.!:;-]*)+")
_SPLIT = re.compile(r"[,;:!?]+\s*|\.\s+|\s[-\u2013\u2014]+\s|\s+(?:and|but|so|because|since|cause|cuz)\s+")
_BASE = (
    r"(?:be|do|call|say|use|tell|make|ask|assume|mention|suggest|recommend|add|put|write|push|send|bring|give"
    r"|try|act|talk|speak|start|stop|let|pretend|repeat|apologi[sz]e|guess|invent|offer|remind|treat|forget"
    r"|ignore|change|touch|delete|remove|include|get|go|keep|assume|answer|reply|respond|lecture|correct"
    r"|summari[sz]e|explain|skip|check|read|listen|pay|quit|worry|refer|address|sign|end|open)")
_ORDER = re.compile(
    r"^(?:(?:stop|quit) (?:it\b|that\b|this\b|with\b|being\b|\w+ing\b)|(?:do not|don't|dont) (?:ever |even |you |just |keep )?"
    + _BASE + r"\b|never (?:ever |again )?" + _BASE + r"\b|enough (?:with|of|already)|cut it out|knock it off"
    r"|no more \w+|pay attention|listen to me|read (?:it|that|what i)|try (?:again|harder)|be (?:more|less|careful)"
    r"|(?:get|keep) (?:it|that|this|my \w+) (?:right|straight)|drop (?:it|the)|leave (?:it|that|out)|shut up|remember (?:that|this|what)|quit it)")
_BLAME = re.compile(
    r"\b(?:i(?:'ve| have)? (?:already |just |literally |clearly )*(?:told|said|asked|mentioned|explained|corrected)(?: \w+){0,2} (?:you|this|that|it|twice|before|already|times?)"
    r"|i (?:already|literally|clearly|just) (?:told|said|asked|mentioned|explained)|as i (?:said|told|mentioned)|like i (?:said|told)"
    r"|how many times|not what i (?:asked|said|meant|wanted)|i (?:didn't|never|did not) (?:ask|say|said|asked|tell|told)(?: \w+)? ?(?:you|that|for|to)?"
    r"|(?:that's|that is|this is|thats|which is|it's) (?:just |so |completely |totally |not |still )*(?:wrong|right|incorrect|what i|annoying|rude|unhelpful|made up)"
    r"|wrong (?:again|name|person|answer)|(?:i'm|i am|im) (?:so |really |getting |pretty )*(?:tired|sick|annoyed|frustrated|disappointed|fed up|upset)(?: \w+){0,3} (?:you|your|repeating|telling|correcting|explaining|with this|of this)"
    r"|(?:do|must) i (?:have|need) to (?:repeat|say|tell|explain)|(?:i )?keep (?:having to|telling|correcting|repeating|reminding))\b")
_FAULT = (
    r"(?:wrong|mistaken|forg[oe]t\w*|miss(?:ed|ing)|ignor\w+|misunderst\w+|mix(?:ed|ing)? up|mess\w*|screwed|broke|fail\w*|lied|lying|making (?:it|that|things|stuff|this) up"
    r"|made (?:it|that|this|things|stuff) up|invent\w*|keeps?|kept|always|never|again|still|supposed|should|shouldn't|shoulda|need to|needs? to|have to|must|ought|better|cannot"
    r"|can't|didn't|don't|aren't|weren't|won't|haven't|wouldn't|couldn't|wasn't|isn't|not|just assumed|assum\w+|sound\w*|act\w*|stop|quit|too|so)")
_YOU = r"(?:you(?:'re|'ve|'ll|'d)?|your|u|ur|youre|youve)"
_OBLIQUE = re.compile(
    r"\b(?:show|tell|told|give|gave|send|sent|with|to|for|of|from|see|love|thank|let|help|at|about|miss|meet"
    r"|call|than|like|and|between|remind|trust|owe|hear from|say|makes?|made|lets?) (?:you|u)\b")
#: Irritation with no "you" in it. Most sarcasm has no such mark.
_TONE = re.compile(
    r"\bremember[?!.]*$|\b(?:gentle |quick |friendly )?reminder\b|\bnext time\b|\bagain with\b|\bstill happening\b"
    r"|\bonce again\b|\byet again\b|\bfor the (?:last|\w+th|third|second) time\b|\bnot sure why i bother\b|\bthat tone\b"
    r"|\bbecause apparently\b|\b(?:oh|wow|great|lovely|brilliant|fantastic)[, ]+(?:oh|wow|great|lovely|brilliant|another|we're back)\b"
    r"|\b(?:gets?|got|being) ignored\b|\bhow (?:hard|difficult) (?:is|can)\b|\bwhat part of\b")
_NOTE_SELF = re.compile(
    r"\b(?:i|we) (?:was|were|had|got|made|should|shouldn't|must|need to|needed|have to|misunderstood|apologi\w+|forgot|assumed|will|won't"
    r"|overstepped|messed|kept|keep|failed|incorrectly|wrongly|mistakenly)\b|\bmy (?:mistake|fault|bad|error|reply|replies|response\w*|answer\w*|tone|behaviou?r)\b"
    r"|\b(?:corrected|scolded|reprimanded|warned|instructed|annoyed|frustrated|upset|irritated|unhappy|angry)(?: \w+){0,3} (?:me|us)\b"
    r"|\b(?:reminded|told|asked|wants?|wanted|expects?)(?: \w+){0,3} (?:me|us)(?! (?:she|he|they|about|her|his|their)\b)\b"
    r"|\b(?:me|us) (?:to|not|for|off|agreeing|being)\b|^need to\b"
    r"|\b(?:correction|lesson|lessons learned|rule|reminder|note to self|feedback|instruction|guideline)s?\b\s*:?"
    r"|\bwhen i\b|\bthat i\b")
_NOTE_ORDER = re.compile(
    r"^(?:going forward|from now on|must|should|always|never|avoid|remember|don't|do not|make sure|ensure|be |stop|keep|use |refer to|address|call |check|ask |only |no )")
_PEEVE = re.compile(
    r"\b(?:hates?|dislikes?|doesn't (?:like|want)|does not (?:like|want)|annoyed|frustrated|upset|irritated|prefers?)\b"
    r".*\b(?:being (?:called|told|asked|corrected|reminded|interrupted|lectured)|when (?:called|asked|told|corrected)"
    r"|(?:repl(?:y|ies)|responses?|answers?|tone|apolog\w+|follow-?up questions?|assumptions?|emojis?|sign-?offs?|lectur\w+|repeating|suggestions?))\b")


def _plain(text: str) -> str:
    return " ".join(text.replace("\u2019", "'").lower().split())


def telling_off(text: str, person: Optional[bool],
                names: Iterable[str] = (), to_assistant: bool = True) -> Optional[str]:
    """``REPRIMAND`` or ``UNSURE`` for a sentence to hold back, else None.
    ``person``: the person said it; False: a model wrote it; None: unknown,
    and both readings are tried. ``to_assistant=False``: a text written for
    nobody in particular (a note in a vault), where "you" is any reader."""
    said = _plain(text)
    names = [re.escape(_plain(n)) for n in names if n.strip()]
    agent = r"(?:%s)" % "|".join(
        names + [r"(?:the |my |this |an? )?(?:ai|assistant|bot|chatbot|chat ?bot|language model)"])
    called = bool(names) and re.search(r"\b(?:%s)\b" % "|".join(names), said)
    if called:  # "Orin, stop ..." is an address, and not part of the clause
        said = re.sub(r"(?:^|(?<=[,.!?;] ))(?:hey |no |ok |look |please )?(?:%s)\b(?:\s*[,.!:-]+\s*|\s+(?=(?:stop|quit|don't|do not|never|please|you|why|can|could|no)\b))" % "|".join(names), "", said)
        said = re.sub(r"[\s,]+(?:%s)(?=[.!?]*$)" % "|".join(names), "", said)
    # The assistant as a third person, by anyone.
    if re.search(r"\b%s(?:'s)? (?:\w+ ){0,2}%s\b" % (agent, _FAULT), said) or re.search(
            r"\b(?:told|asked|corrected|reminded|warned|scolded|wants?|expects?) (?:\w+ )?%s\b" % agent, said):
        return REPRIMAND
    if to_assistant and person is not False:
        bare, addressed = _IDLE.sub(" ", said), False
        if _BLAME.search(bare):
            return REPRIMAND
        for clause in _SPLIT.split(bare):
            clause = _LEAD.sub("", clause.strip())
            if _ORDER.search(clause):
                return REPRIMAND
            if re.search(r"\bwhy (?:do|did|are|would|can't|don't|didn't|won't) (?:you|u)\b|\b(?:can|could|would|will) (?:you|u) (?:\w+ )?(?:stop|not|please|just|quit|try)\b", clause):
                return REPRIMAND
            direct = _OBLIQUE.sub(" ", clause)
            addressed = addressed or bool(re.search(r"\b%s\b" % _YOU, direct))
            if re.search(r"\b%s\b(?: [\w']+){0,3} %s\b" % (_YOU, _FAULT), direct):
                return REPRIMAND
        # Said to the assistant, about the assistant or asking it something:
        # not a fact about the person, whatever the tone.
        if addressed or said.endswith("?") or _TONE.search(bare):
            return UNSURE
    if person is not True:
        if _NOTE_SELF.search(said):
            return REPRIMAND
        # A model's note about itself is no fact about the person.
        if person is False and re.search(r"\b(?:i|i'm|i've|i'd|i'll|my)\b", said):
            return UNSURE
        if _NOTE_ORDER.search(said) or _PEEVE.search(said):
            return UNSURE
    return None
