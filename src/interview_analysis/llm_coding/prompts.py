"""Prompts, built from the study config.

The codebook text (`render_codebook`) is the same for the LLM and for the human
coders, so the human validation tests exactly what the model was given.
Order inside a scoring call: fixed rules + codebook first (system message, identical
for every call so Ollama can reuse it), then summary, previous exchanges, question,
answer.
"""

from __future__ import annotations

import hashlib
import re
from typing import Any

from interview_analysis.preprocessing.qa_pairs import asks_something

# bump when the wording of the templates below changes (separate, so that changing the
# scoring rules does not invalidate the summaries)
TEMPLATE_VERSION = "v2"  # scoring
SUMMARY_TEMPLATE_VERSION = "v1"

STATUS_DEFINITIONS = {
    "lived": (
        "the participant says they actually experienced it during the session. "
        "Score 1-4, quote required."
    ),
    "hypothetical": (
        "imagined, wished, conditional, or about another situation "
        '("it would be nice to float", "maybe if it lasted longer"). Score 1-4, quote required.'
    ),
    "denied": (
        "the participant says they did NOT have THIS specific experience. Score 0, the quote "
        'is the words of the denial. A general "nothing changed" or "nothing special" is '
        "absent, not denied."
    ),
    "absent": 'the answer does not talk about it. Score 0, quote "".',
}


# ---------------------------------------------------------------- blinding


def redact(text: str, study: dict[str, Any]) -> str:
    blind = study.get("blind") or {}
    repl = blind.get("redaction", "[...]")
    for pat in blind.get("redact_patterns") or []:
        text = re.sub(pat, repl, text, flags=re.IGNORECASE)
    terms = blind.get("redact_terms") or []
    if terms:
        alt = "|".join(re.escape(t) for t in sorted(terms, key=len, reverse=True))
        text = re.sub(rf"\b(?:{alt})\b", repl, text, flags=re.IGNORECASE)
    return text


# ---------------------------------------------------------------- codebook


def dimension_names(study: dict[str, Any]) -> list[str]:
    return [d["name"] for d in study.get("coding_dimensions", [])]


def _one_line(text: Any) -> str:
    return " ".join(str(text).split())


def _bullets(title: str, items: Any) -> list[str]:
    """A titled list, or nothing when there are no items."""
    return ["", f"{title}:"] + [f"- {x}" for x in items] if items else []


def _example_lines(ex: dict[str, Any]) -> list[str]:
    out = [
        "",
        "Example:",
        f'- Question: "{ex["question"]}"',
        f'- Answer: "{ex["answer"]}"',
        f'- Coding: score {ex["score"]}, {ex["status"]}, quote "{ex.get("quote", "")}"',
    ]
    if ex.get("why"):
        out.append(f"- Why: {_one_line(ex['why'])}")
    return out


def _dimension_lines(
    d: dict[str, Any], default_levels: dict[Any, Any], examples: bool = True
) -> list[str]:
    levels = d.get("levels") or default_levels
    out = ["", f"### {d['name']}", "", f"Definition: {_one_line(d.get('definition', 'TODO'))}"]
    out += _bullets("Counts", d.get("includes"))
    out += _bullets("Does not count", d.get("excludes"))
    out += _bullets("Score levels", [f"{k}: {v}" for k, v in levels.items()])
    for ex in (d.get("examples") or []) if examples else []:
        out += _example_lines(ex)
    return out


def render_codebook(
    study: dict[str, Any], statuses: list[str] | None = None, examples: bool = True
) -> str:
    """Markdown codebook: status definitions + one section per dimension.

    examples=False leaves out the worked examples (zero-shot instead of few-shot).
    """
    statuses = statuses or list(STATUS_DEFINITIONS)
    default_levels = study.get("score_levels") or {}
    out = ["### Status (for each dimension)", ""]
    out += [f"- **{s}**: {STATUS_DEFINITIONS.get(s, '')}" for s in statuses]
    for d in study.get("coding_dimensions", []):
        out += _dimension_lines(d, default_levels, examples)
    return "\n".join(out)


# ---------------------------------------------------------------- scoring


def scoring_system_prompt(study: dict[str, Any], llm_cfg: dict[str, Any]) -> str:
    scoring = llm_cfg.get("scoring", {})
    lo, hi = scoring.get("scale", [0, 4])
    dims = ", ".join(dimension_names(study))
    return f"""You code answers from research interviews, following a coding protocol.
Each participant was interviewed about an experience they just had.

Rules:
1. Code only what the participant says in the ANSWER. The summary, the previous
   exchanges and the question are only there to understand what the answer refers to
   (pronouns like "it", short answers like "yes, a bit").
2. A short answer that confirms an experience the question asks about counts as that
   experience. Repeating the interviewer's words without confirming them does not.
3. quote: copy the shortest exact words from the ANSWER that support the coding. Never
   paraphrase, never quote the question or the context. A quote is required for lived,
   hypothetical and denied; use "" only when status is absent. If you cannot find words
   in the answer to quote, the status is absent.
4. status: lived, hypothetical, denied or absent (definitions below).
5. score: {lo} to {hi}, using the score levels of the dimension. absent and denied are 0;
   lived and hypothetical are at least 1.
6. Each dimension needs its own evidence. One dimension never implies another (feeling
   floating is not by itself bodily dissolution; being outside one's body is not by itself
   a lack of presence). Check the "Does not count" list of each dimension.
7. Most answers are about none of the dimensions: then every dimension is absent, score 0.
8. rationale: one short sentence, consistent with the status and score you give.
"[...]" marks words that were removed on purpose; do not guess them.

CODING PROTOCOL

{render_codebook(study, scoring.get("status"), scoring.get("few_shot", True))}

Return JSON only, with one entry for each dimension: {dims}."""


SCORING_USER_TEMPLATE = """INTERVIEW SUMMARY (context only):
{summary}

PREVIOUS EXCHANGES (context only):
{previous}

CURRENT QUESTION:
Interviewer: {question}

ANSWER TO CODE:
Participant: {answer}"""


# An interviewer turn this short that is not a question ("No worries.", "At the end.") is not
# the real question: the participant is still answering an earlier one. Same idea as topics/,
# but a short question ("And how did you feel?") is a real question and keeps it alone.
EARLIER_QUESTION_NOTE = ("\n(Only a short prompt to go on. The question the participant is "
                         'still answering was: "{question}")')


def earlier_question(answers: list[dict[str, Any]], i: int, max_words: int) -> str | None:
    """If the question of answers[i] is short (max_words or less) and doesn't ask anything,
    the last longer question before it."""
    question = answers[i]["question"]
    if not max_words or len(question.split()) > max_words or asks_something(question):
        return None
    for p in reversed(answers[:i]):
        if len(p["question"].split()) > max_words:
            return p["question"]
    return None


def scoring_user_prompt(
    pair: dict[str, Any],
    previous: list[dict[str, Any]] | None,
    summary: str | None,
    study: dict[str, Any],
    earlier: str | None = None,
) -> str:
    """previous / summary = None: not given to the model (not the same as the start of the interview).

    earlier: the question the participant is still answering, when the current one is short.
    """
    question = redact(pair["question"], study) or "(nothing)"
    if earlier:
        question += EARLIER_QUESTION_NOTE.format(question=redact(earlier, study))
    prev = "\n".join(
        f"Interviewer: {redact(p['question'], study) or '(nothing)'}\n"
        f"Participant: {redact(p['answer'], study)}"
        for p in previous or []
    )
    return SCORING_USER_TEMPLATE.format(
        summary=summary or "(not given)",
        previous=prev or ("(not given)" if previous is None else "(none, this is the start of the interview)"),
        question=question,
        answer=redact(pair["answer"], study),
    )


def scoring_prompt_version(study: dict[str, Any], llm_cfg: dict[str, Any]) -> str:
    ctx = llm_cfg.get("context", {})
    # the JSON field order is not in the prompt text, so it is added here, only when it
    # is not the default (the versions of the runs made before this switch stay the same)
    order = [] if llm_cfg.get("scoring", {}).get("reasoning_first", True) else ["score_first"]
    short = ctx.get("short_question_words") or 0  # same idea: only when it is on
    earlier = [EARLIER_QUESTION_NOTE, f"short_question_words={short}", "not_a_question"] if short else []
    return _hash(
        TEMPLATE_VERSION,
        scoring_system_prompt(study, llm_cfg),
        SCORING_USER_TEMPLATE,
        str(ctx.get("previous_exchanges")),
        str(ctx.get("use_interview_summary")),
        str(study.get("blind")),
        *order,
        *earlier,
    )


# ---------------------------------------------------------------- summaries


def summary_system_prompt(llm_cfg: dict[str, Any]) -> str:
    n = llm_cfg.get("summary", {}).get("max_words", 150)
    return f"""You summarize research interviews.
Write a neutral summary of what the participant describes about their experience,
in at most {n} words, in the third person ("the participant...").
- Report what they say, in the order it matters to them. No interpretation, no scores.
- Keep what helps to understand later short answers (what "it" or "that" refers to).
- Do not guess anything about the study conditions; "[...]" marks words removed on purpose.
Return only the summary text."""


def summary_user_prompt(pairs: list[dict[str, Any]], study: dict[str, Any]) -> str:
    lines = []
    for p in pairs:
        if p["question"]:
            lines.append(f"Interviewer: {redact(p['question'], study)}")
        lines.append(f"Participant: {redact(p['answer'], study)}")
    return "INTERVIEW TRANSCRIPT:\n" + "\n".join(lines)


def summary_prompt_version(study: dict[str, Any], llm_cfg: dict[str, Any]) -> str:
    # "v1" was hashed under the name TEMPLATE_VERSION, the value is what counts
    return _hash(SUMMARY_TEMPLATE_VERSION, summary_system_prompt(llm_cfg), str(study.get("blind")))


# ---------------------------------------------------------------- topic summaries

# one short summary per interview and topic, from the answers coded > 0 for that topic only
# (not the whole interview: with the whole context the model mixed things up)
TOPIC_SUMMARY_TEMPLATE_VERSION = "v1"


def topic_summary_system_prompt() -> str:
    return """You summarize what one participant of a research interview says about one topic.
You get the topic's definition and the participant's answers that mention it. These answers
often talk about other things too: leave those out.
Write at most 2 sentences (under 60 words), in the third person ("the participant..."):
- Only what these answers say about THIS topic. Nothing about other topics, no
  interpretation, no score, nothing added.
- Say how they describe it (what it felt like, when, how strong), close to their own words.
- "[...]" marks words removed on purpose: do not guess them.
Return only the summary text."""


def topic_summary_user_prompt(
    dim: dict[str, Any], pairs: list[dict[str, Any]], study: dict[str, Any]
) -> str:
    lines = [f"TOPIC: {dim['name']}", f"Definition: {_one_line(dim.get('definition', ''))}",
             "", "ANSWERS ABOUT THIS TOPIC:"]
    for p in pairs:
        lines.append(f"Interviewer: {redact(p['question'], study) or '(nothing)'}")
        lines.append(f"Participant: {redact(p['answer'], study)}")
    return "\n".join(lines)


def topic_summary_prompt_version(dim: dict[str, Any], study: dict[str, Any]) -> str:
    return _hash(TOPIC_SUMMARY_TEMPLATE_VERSION, topic_summary_system_prompt(), dim["name"],
                 _one_line(dim.get("definition", "")), str(study.get("blind")))


def _hash(*parts: str) -> str:
    return hashlib.sha256("\x1f".join(parts).encode()).hexdigest()[:10]
