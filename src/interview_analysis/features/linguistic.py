"""Rule-based classification of experimenter questions and participant answers.

Question types (of the last question in an experimenter turn):
    closed        yes/no question                       "Did you feel lighter this time?"
    open          wh-question or invitation to describe "How did you find it?" / "Can you
    describe..."
    confirmation  checks an interpretation              "So you mean...?" / "..., right?" /
    declarative questions
    alternative   offers options                        "Stronger in the first part or...?"
    scale         asks for a rating or an amount
    other         elliptic prompts                      "And nausea?"

Answer types: yes, no, hedged, descriptive, clarification (participant asks back), backchannel (mm,
okay).
A manual audit of 40 random pairs found ~85 % correct question types.
"""

from __future__ import annotations

import re

QUESTION_TYPES = ["closed", "open", "confirmation", "alternative", "scale", "other"]
ANSWER_TYPES = ["yes", "no", "hedged", "descriptive", "clarification", "backchannel"]

_LEAD = r"^\W*(?:(?:so|and|okay|ok|now|then|but|alright|right|well|yeah|yes|i see|uh|um)\W+)*"
CONFIRM_RE = re.compile(
    r"(,\s*right\s*\?\s*$|\b(?:you mean|you(?:'re| are) saying|that means|in other words)\b|"
    + _LEAD
    + r"(?:so |like |just )*(?:you (?:feel|felt|said|say|think) (?:like|that)|it(?:'s| is|"
    r" was) like|so you|basically you)\b)",
    re.IGNORECASE,
)
ALTERNATIVE_RE = re.compile(
    r"\bor\b(?:\W+\w+){0,7}\W*\?\s*$|\bor\s*(?:what|not|something)?\W*\?\s*$|\bor\.{2,}",
    re.IGNORECASE,
)
INVITE_RE = re.compile(
    r"\b(can you (?:describe|tell|elaborate|explain|talk|share|say)|could you (?:describe|tell|"
    r"elaborate|explain)|"
    r"tell (?:me|us)|describe|elaborate|(?:any|some) (?:specific )?(?:comments?|thoughts|other|"
    r"sensations?|specifics)|"
    r"any specific|anything (?:else|to share|special)|feel free to share|want to share|"
    r"like to share)\b",
    re.IGNORECASE,
)
SCALE_RE = re.compile(
    r"\b(scale|rate|rating|ratings|from (?:zero|one|0|1) to|out of (?:ten|10|seven|7)|score|"
    r"how much)\b",
    re.IGNORECASE,
)
CLAUSE_RE = re.compile(
    r"\b(how|what|why|where|which|who|do you|did you|does it|do they|is (?:it|there|this|that)|"
    r"was (?:it|there|this|that)|"
    r"are (?:you|they|there)|were (?:you|they|there)|have you|has it|can you|could you|would you|"
    r"will you)\b",
    re.IGNORECASE,
)
WH_QUESTION_RE = re.compile(
    r"(^\W*(?:(?:so|and|but|like|just|okay|yeah|then|or)\W+)*(?:how|what|why|where|which|who)\b)|"
    r"\b(?:how|what|why|where|which|who)\s+(?:\w+\s+)?(?:do|did|does|is|was|are|were|can|could|"
    r"would|should|will|have|has)\b",
    re.IGNORECASE,
)
_WH = {"how", "what", "why", "where", "which", "who"}

_ANSWER_PREFIX = r"^\W*(?:(?:uh|um+|hmm+|mm+|well|so|oh)\W+)*"
# Linear-time form (no nested optional \W* around the repeated group): see Sonar ReDoS rule.
BACKCHANNEL_RE = re.compile(
    r"^\W*(?:(?:uh|um+|hmm+|hm|mm+|mhm|ah|oh|okay|ok|yeah|i see|right)\b\W*)+$", re.IGNORECASE
)
NO_RE = re.compile(
    _ANSWER_PREFIX
    + r"(no|nope|not really|not at all|i didn'?t|i don'?t think so|i wasn'?t|it wasn'?t|never|"
    r"nothing)\b",
    re.IGNORECASE,
)
HEDGE_RE = re.compile(
    _ANSWER_PREFIX
    + r"(maybe|a bit|a little|kind of|sort of|somewhat|slightly|partly|sometimes|i think|i guess|"
    r"not sure|i don'?t know|hard to say|it depends|yes and no|more or less)\b",
    re.IGNORECASE,
)
YES_RE = re.compile(
    _ANSWER_PREFIX
    + r"(yes|yeah|yep|yup|sure|definitely|of course|exactly|right|true|correct|absolutely)\b",
    re.IGNORECASE,
)
CLARIFICATION_RE = re.compile(
    r"^\W*(?:\w+\W+){0,6}?(you mean|what do you mean|sorry\?|pardon|which one|can you repeat|"
    r"like what|"
    r"in what sense|what (?:is|was) the question)",
    re.IGNORECASE,
)
HESITATION_RE = re.compile(
    r"^\W*(?:uh|um+|hmm+|hm|mm+|er+m?|well|i think|i guess|i don'?t know|maybe|let me|i mean)\b",
    re.IGNORECASE,
)
UNCERTAINTY_RE = re.compile(
    r"\b(i don'?t know|not sure|hard to say|difficult to (?:say|describe|explain)|i guess|maybe|"
    r"perhaps|"
    r"i don'?t remember|can'?t remember|i'?m not certain)\b",
    re.IGNORECASE,
)


def sentences(text: str) -> list[str]:
    return [s for s in re.split(r"(?<=[.?!])\s+", text.strip()) if s]


def classify_question(turn_text: str) -> tuple[bool, str, str]:
    """Return (is_question, question_type, question_sentence) for an experimenter turn."""
    sents = sentences(turn_text)
    questions = [s for s in sents if "?" in s]
    q = questions[-1] if questions else (sents[-1] if sents else turn_text)
    if not questions and not CLAUSE_RE.search(q):
        return False, "none", q
    if INVITE_RE.search(q):
        return True, "open", q
    if ALTERNATIVE_RE.search(q):
        return True, "alternative", q
    if WH_QUESTION_RE.search(q):
        return True, "open", q
    if CONFIRM_RE.search(q):
        return True, "confirmation", q
    if SCALE_RE.search(q):
        return True, "scale", q
    clauses = CLAUSE_RE.findall(q)
    if clauses:
        return True, ("open" if clauses[0].lower() in _WH else "closed"), q
    if len(re.findall(r"[A-Za-z']+", q)) >= 5:
        return True, "confirmation", q  # declarative question ("So both is fine for you?")
    return True, "other", q


def answer_type(answer: str) -> str:
    if BACKCHANNEL_RE.match(answer):
        return "backchannel"
    if CLARIFICATION_RE.search(answer[:120]) and "?" in answer[:160]:
        return "clarification"
    if NO_RE.search(answer):
        return "no"
    if HEDGE_RE.search(answer):
        return "hedged"
    if YES_RE.search(answer):
        return "yes"
    return "descriptive"


def question_topic(question: str, topics: dict[str, re.Pattern]) -> str:
    """First matching topic from the study config, else 'other'."""
    for name, pattern in topics.items():
        if pattern.search(question):
            return name
    return "other"
