"""How themes appear in interviews: spontaneous or elicited, shared or individual.

Follows the topic pipeline (04_topic-exploration): it takes the themes found in the answers and asks, for each
theme, whether participants bring it up on their own or because the interviewer asked about it,
and whether it is shared by many participants or carried by a few. A Gaussian mixture then groups
the themes by these profiles, and a bootstrap over participants says how stable each grouping is.

Generic input, so any corpus works (three tables, no quotes needed except the questions):

    answers   one row per answer: answer_id, interview_id, participant, index (position in the
              interview), question (what the interviewer said before the answer)
    mentions  one row per (answer, theme): answer_id, theme_id
    themes    one row per theme: theme_id, name, description (optional)

Whether a question solicits a theme is decided by a judge: `OllamaJudge` (local LLM, cached) or
`LexicalJudge` (TF-IDF similarity, no LLM, for tests and as a cross-check).

Command line (three CSV files in, one CSV out):

    python -m interview_analysis.analysis.theme_dynamics \\
        --answers answers.csv --mentions mentions.csv --themes themes.csv \\
        --judge ollama --model qwen2.5:7b --strict --out theme_profiles.csv

`--strict` uses the strict judge prompt (the question must name or describe the theme). On the
Sync/Async interviews the first prompt over-detected solicitations and the strict one missed some,
so running both gives a lower and an upper estimate of spontaneity (see notebook 06).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

PROFILE_FEATURES = ["spontaneity", "coverage", "first_spontaneous", "concentration"]
JUDGE_VERSION = "v1"  # change when the judge prompt changes: the cache keys depend on it


# --------------------------------------------------------------------------- input checks


def check_inputs(answers: pd.DataFrame, mentions: pd.DataFrame, themes: pd.DataFrame) -> None:
    """Fail early, with a readable message, if a table misses a column."""
    need = {
        "answers": (answers, ["answer_id", "interview_id", "participant", "index", "question"]),
        "mentions": (mentions, ["answer_id", "theme_id"]),
        "themes": (themes, ["theme_id", "name"]),
    }
    for name, (df, cols) in need.items():
        missing = [c for c in cols if c not in df.columns]
        if missing:
            raise ValueError(f"{name} is missing the columns {missing}")
    unknown = set(mentions["answer_id"]) - set(answers["answer_id"])
    if unknown:
        raise ValueError(f"{len(unknown)} mentions point to answers that are not in `answers`")


def theme_text(themes: pd.DataFrame) -> dict[Any, str]:
    """Name + description of each theme, as given to the judges."""
    desc = themes["description"] if "description" in themes else pd.Series("", index=themes.index)
    return {
        t: f"{n}. {d}".strip(". ") if isinstance(d, str) and d else str(n)
        for t, n, d in zip(themes["theme_id"], themes["name"], desc.fillna(""), strict=True)
    }


# --------------------------------------------------------------------------- judges


def _last_words(text: str, n: int) -> str:
    words = str(text).split()
    return " ".join(words[-n:])


class LexicalJudge:
    """A question solicits a theme if their TF-IDF cosine similarity is above `threshold`.

    No LLM: fast and reproducible, but it only sees shared words ("floating" in the question and
    in the theme). Used for tests, and as a cross-check of the LLM judge.
    """

    def __init__(self, threshold: float = 0.15, max_question_words: int = 80):
        self.threshold = threshold
        self.max_question_words = max_question_words

    def __call__(self, questions: list[str], themes: dict[Any, str]) -> list[list[Any]]:
        ids = list(themes)
        q = [_last_words(x, self.max_question_words) for x in questions]
        vec = TfidfVectorizer(stop_words="english", sublinear_tf=True).fit(
            q + list(themes.values())
        )
        sim = cosine_similarity(vec.transform(q), vec.transform(list(themes.values())))
        return [[ids[j] for j in np.where(row >= self.threshold)[0]] for row in sim]


def ollama_host(llm_cfg: dict) -> str | None:
    """Ollama address: the job's own port on a cluster node (OLLAMA_HOST), else configs/llm.yaml."""
    host = os.environ.get("OLLAMA_HOST") or llm_cfg.get("host")
    if host and "://" not in host:
        host = f"http://{host}"
    return host


JUDGE_SYSTEM = (
    "You read questions asked by an interviewer after a virtual-reality experiment. For each "
    "question, list the themes that the question asks about, names, or suggests to the "
    "participant. A theme counts only if the question itself points the participant towards it. "
    "Open questions such as 'How did you feel?' or 'Anything else?' solicit no theme. Answer with "
    "the theme ids only, in the JSON format given."
)


STRICT_JUDGE_SYSTEM = (
    "You read one question asked by an interviewer after a virtual-reality experiment, and a "
    "list of themes. Return only the themes that the question itself explicitly asks about, "
    "names or describes (for example 'Did you feel lighter?' asks about lightness). Do not return "
    "a theme because it belongs to the same general area as the question, or because the "
    "participant might talk about it in the answer. Open questions ('How was it?', 'What did you "
    "feel?', 'Anything else?') and follow-ups that name no theme ('Can you say more?') solicit "
    "no theme: return an empty list. Most questions solicit no theme or one theme. Answer with "
    "the theme ids only, in the JSON format given."
)

JUDGE_PROMPTS = {"default": JUDGE_SYSTEM, "strict": STRICT_JUDGE_SYSTEM}

CLASSIFY_SYSTEM = (
    "You read one exchange from an interview after a virtual-reality experiment: the "
    "interviewer's question and the participant's answer. List the themes that the participant's "
    "answer talks about (describes, confirms or denies). Use the question only to understand short "
    "answers such as 'yes, a bit': a theme that appears only in the question does not count. If "
    "the answer is about none of the themes, return an empty list. Answer with the theme ids "
    "only, in the JSON format given."
)


class OllamaJudge:
    """Local LLM judge: for each text, which of the given themes apply. Cached in a JSONL file.

    One call per distinct text. By default the texts are interviewer questions and the judge says
    which themes they solicit (JUDGE_SYSTEM); with `system=CLASSIFY_SYSTEM, label="Exchange"` the
    texts are question + answer and it says which themes the answer talks about.
    `chat` is any callable with the interface of llm_coding.client.OllamaChat (messages, format,
    options) -> result with `.content`, so tests can pass a fake one.
    """

    def __init__(
        self,
        chat: Callable[..., Any],
        model: str,
        cache: str | Path | None = None,
        max_question_words: int = 120,
        temperature: float = 0.0,
        seed: int = 42,
        system: str = JUDGE_SYSTEM,
        label: str = "Question",
    ):
        self.chat, self.model = chat, model
        self.cache = Path(cache) if cache else None
        self.max_question_words = max_question_words
        self.options = {"temperature": temperature, "seed": seed}
        self.system, self.label = system, label
        self._cached: dict[str, list[Any]] | None = None

    def _key(self, question: str, themes: dict[Any, str]) -> str:
        parts = [JUDGE_VERSION, self.model, question, sorted(map(str, themes.items()))]
        if (self.system, self.label) != (JUDGE_SYSTEM, "Question"):  # keeps older caches valid
            parts += [self.system, self.label]
        return hashlib.sha1(json.dumps(parts).encode()).hexdigest()

    def _load_cache(self) -> dict[str, list[Any]]:
        if self._cached is None:  # read the file once, then keep it in memory
            self._cached = {}
            if self.cache and self.cache.exists():
                for line in self.cache.read_text().splitlines():
                    if line.strip():
                        r = json.loads(line)
                        self._cached[r["key"]] = r["theme_ids"]
        return self._cached

    def __call__(self, questions: list[str], themes: dict[Any, str]) -> list[list[Any]]:
        ids = [str(t) for t in themes]
        listing = "\n".join(f"- {t}: {d}" for t, d in themes.items())
        schema = {
            "type": "object",
            "properties": {
                "theme_ids": {"type": "array", "items": {"type": "string", "enum": ids}}
            },
            "required": ["theme_ids"],
        }
        cached = self._load_cache()
        by_id = {str(t): t for t in themes}
        out = []
        for question in questions:
            q = _last_words(question, self.max_question_words)
            key = self._key(q, themes)
            if key not in cached:
                messages = [
                    {"role": "system", "content": self.system},
                    {"role": "user", "content": f"Themes:\n{listing}\n\n{self.label}: {q}"},
                ]
                reply = self.chat(messages, format=schema, options=self.options)
                try:
                    got = json.loads(reply.content).get("theme_ids", [])
                except (json.JSONDecodeError, AttributeError):
                    got = []
                cached[key] = [t for t in got if t in by_id]
                if self.cache:
                    self.cache.parent.mkdir(parents=True, exist_ok=True)
                    with self.cache.open("a") as f:
                        f.write(json.dumps({"key": key, "theme_ids": cached[key]}) + "\n")
            out.append([by_id[t] for t in cached[key]])
        return out


class HierarchicalJudge:
    """Two-stage judge for long lists: first the groups (themes), then the items (topics) inside
    the groups picked. Each stage is a judge such as OllamaJudge, so both stages are cached.

    groups: group id -> list of item ids; group_text: group id -> text shown in stage 1.
    """

    def __init__(
        self,
        stage1: Callable[..., list[list[Any]]],
        stage2: Callable[..., list[list[Any]]],
        groups: dict[Any, list[Any]],
        group_text: dict[Any, str],
    ):
        self.stage1, self.stage2 = stage1, stage2
        self.groups, self.group_text = groups, group_text

    def __call__(self, texts: list[str], items: dict[Any, str]) -> list[list[Any]]:
        picked_groups = self.stage1(texts, self.group_text)
        out: list[list[Any]] = [[] for _ in texts]
        for g, members in self.groups.items():
            idx = [i for i, gs in enumerate(picked_groups) if g in gs]
            if not idx:
                continue
            options = {t: items[t] for t in members if t in items}
            for i, picked in zip(idx, self.stage2([texts[i] for i in idx], options), strict=True):
                out[i] += picked
        return out


def hierarchical_ollama_judge(
    chat: Callable[..., Any],
    model: str,
    groups: dict[Any, list[Any]],
    group_text: dict[Any, str],
    cache: str | Path | None = None,
    **judge_kwargs: Any,
) -> HierarchicalJudge:
    """Two-stage OllamaJudge (same cache for both stages). Build it the same way everywhere it
    is used (scripts and notebook) so that the cache keys match."""
    stage = OllamaJudge(chat, model, cache=cache, **judge_kwargs)
    return HierarchicalJudge(stage, stage, groups, group_text)


TOPIC_JUDGES = ("default", "strict", "strict-flat")


def topic_judge(
    variant: str,
    chat: Callable[..., Any],
    model: str,
    groups: dict[Any, list[Any]],
    group_text: dict[Any, str],
    cache: str | Path | None = None,
) -> Callable[..., list[list[Any]]]:
    """Solicitation judge for the topics, built the same way in the scripts and the notebook.

    default: two stages (themes, then topics), first prompt; strict: two stages, strict prompt
    (the question must name or describe the topic); strict-flat: strict prompt, all topics in one
    call. The variants have different cache keys, so they can share one cache file.
    """
    if variant not in TOPIC_JUDGES:
        raise ValueError(f"judge variant must be one of {TOPIC_JUDGES}, not {variant!r}")
    if variant == "default":
        return hierarchical_ollama_judge(chat, model, groups, group_text, cache=cache)
    if variant == "strict":
        return hierarchical_ollama_judge(
            chat, model, groups, group_text, cache=cache, system=STRICT_JUDGE_SYSTEM
        )
    return OllamaJudge(chat, model, cache=cache, system=STRICT_JUDGE_SYSTEM)


def topic_tables(
    topics_csv: str | Path, min_participants: int = 20
) -> tuple[pd.DataFrame, dict[Any, list[Any]], dict[Any, str]]:
    """Topics of the inductive pipeline (topics_ema.csv: theme_id, theme, topic_id, topic,
    n_participants) as a `themes` table, keeping topics mentioned by >= min_participants.

    Returns the table (one row per topic, with its theme in `group`), the topics of each theme,
    and the text of each theme shown in stage 1 of the hierarchical judges.
    """
    t = pd.read_csv(topics_csv)
    t = t[t["n_participants"] >= min_participants]
    table = pd.DataFrame(
        {
            "theme_id": t["topic_id"],
            "name": t["topic"],
            "description": "Part of the theme: " + t["theme"],
            "group": t["theme_id"],
            "group_name": t["theme"],
        }
    ).reset_index(drop=True)
    groups = {g: list(sub["theme_id"]) for g, sub in table.groupby("group", sort=False)}
    group_text = {
        g: f"{sub['group_name'].iloc[0]} (topics: {'; '.join(sub['name'])})"
        for g, sub in table.groupby("group", sort=False)
    }
    return table, groups, group_text


def exchange_text(question: str, answer: str, question_words: int = 60) -> str:
    """What the classifier reads: the end of the question, then the whole answer."""
    return f"Interviewer: {_last_words(question, question_words)}\nParticipant: {answer}"


def solicitations(
    answers: pd.DataFrame, themes: pd.DataFrame, judge: Callable[..., list[list[Any]]]
) -> pd.DataFrame:
    """One row per (answer, theme) whose question solicits the theme."""
    texts = theme_text(themes)
    questions = answers["question"].fillna("").astype(str)
    distinct = questions.drop_duplicates().tolist()
    verdict = dict(zip(distinct, judge(distinct, texts), strict=True))
    rows = [
        {"answer_id": a, "theme_id": t}
        for a, q in zip(answers["answer_id"], questions, strict=True)
        for t in verdict[q]
    ]
    return pd.DataFrame(rows, columns=["answer_id", "theme_id"])


# --------------------------------------------------------------------------- per-theme profile


def theme_profiles(
    answers: pd.DataFrame, mentions: pd.DataFrame, solicited: pd.DataFrame, themes: pd.DataFrame
) -> pd.DataFrame:
    """One row per theme, the values researchers can plot or sort by.

    spontaneity        share of mentions whose question did not solicit the theme (averaged per
                       participant first, so talkative participants do not dominate)
    first_spontaneous  share of interviews where the theme's first mention came before any
                       question soliciting it: the participant introduced it
    coverage           share of all participants who mention the theme (shared vs individual)
    concentration      share of the mentions coming from the 3 participants who mention it most
    persistence        mean number of answers mentioning it, in the interviews where it appears
    asked_rate         share of all questions that solicit the theme (how much it is asked)
    elicitation_lift   P(mention | solicited) / P(mention | not solicited), smoothed
    """
    a = answers[["answer_id", "interview_id", "participant", "index"]]
    sol = set(zip(solicited["answer_id"], solicited["theme_id"], strict=True))
    m = mentions.drop_duplicates(["answer_id", "theme_id"]).merge(a, on="answer_id")
    m["solicited"] = [(x, t) in sol for x, t in zip(m["answer_id"], m["theme_id"], strict=True)]
    n_participants = a["participant"].nunique()
    n_answers = len(a)
    sol_df = solicited.merge(a, on="answer_id")

    rows = []
    for t in themes["theme_id"]:
        mt = m[m["theme_id"] == t]
        st = sol_df[sol_df["theme_id"] == t]
        row: dict[str, Any] = {"theme_id": t, "n_mentions": len(mt)}
        row["n_participants"] = mt["participant"].nunique()
        if mt.empty:
            rows.append(row)
            continue
        per_person = (~mt["solicited"]).groupby(mt["participant"]).mean()
        row["spontaneity"] = per_person.mean()
        first = mt.loc[mt.groupby("interview_id")["index"].idxmin(), ["interview_id", "index"]]
        asked = st.groupby("interview_id")["index"].min()
        first_asked = first["interview_id"].map(asked)
        row["first_spontaneous"] = (first_asked.isna() | (first_asked > first["index"])).mean()
        row["coverage"] = row["n_participants"] / n_participants
        counts = mt.groupby("participant").size().sort_values(ascending=False)
        row["concentration"] = counts.head(3).sum() / counts.sum()
        row["persistence"] = mt.groupby("interview_id").size().mean()
        row["asked_rate"] = len(st) / n_answers
        # +0.5 / +1 smoothing so a theme never mentioned unasked gets a large finite lift
        p_sol = (mt["solicited"].sum() + 0.5) / (len(st) + 1)
        p_free = ((~mt["solicited"]).sum() + 0.5) / (n_answers - len(st) + 1)
        row["elicitation_lift"] = p_sol / p_free if len(st) else np.nan
        rows.append(row)
    measures = [
        "spontaneity",
        "first_spontaneous",
        "coverage",
        "concentration",
        "persistence",
        "asked_rate",
        "elicitation_lift",
    ]
    # same columns even when no theme is mentioned (possible in a small bootstrap sample)
    out = pd.DataFrame(rows).reindex(
        columns=["theme_id", "n_mentions", "n_participants", *measures]
    )
    out = out.merge(themes[["theme_id", "name"]], on="theme_id")
    return out[["theme_id", "name", "n_mentions", "n_participants", *measures]]


# --------------------------------------------------------------------------- Gaussian mixture


def _fit_gmm(X: np.ndarray, k: int, seed: int) -> GaussianMixture:
    return GaussianMixture(
        n_components=k, covariance_type="diag", n_init=10, reg_covar=1e-3, random_state=seed
    ).fit(X)


def choose_k(X: np.ndarray, k_max: int = 4, seed: int = 42) -> tuple[int, dict[int, float]]:
    """Number of profiles by BIC (a small k on purpose: few themes, readable groups)."""
    k_max = max(1, min(k_max, len(X) // 3))  # at least ~3 themes per profile
    bic = {k: _fit_gmm(X, k, seed).bic(X) for k in range(1, k_max + 1)}
    return min(bic, key=bic.get), bic


def _profile_name(centre: pd.Series, spont_cuts: tuple[float, float]) -> str:
    """Readable name of a profile from its centre.

    Coverage is absolute (universal >= 0.9, shared >= 0.5, else individual). Spontaneity is read
    against the themes of the corpus: below the first tercile "elicited", above the second
    "spontaneous", in between "mixed" (in most corpora almost every theme is spontaneous more than
    half the time, so a fixed 0.5 cut would give every profile the same name).
    """
    cov = centre["coverage"]
    who = "universal" if cov >= 0.9 else "shared" if cov >= 0.5 else "individual"
    s = centre["spontaneity"]
    how = "elicited" if s < spont_cuts[0] else "spontaneous" if s > spont_cuts[1] else "mixed"
    return f"{who} · {how}"


def profile_themes(
    profiles: pd.DataFrame,
    answers: pd.DataFrame,
    mentions: pd.DataFrame,
    solicited: pd.DataFrame,
    themes: pd.DataFrame,
    features: list[str] | None = None,
    k: int | None = None,
    n_boot: int = 200,
    seed: int = 42,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Group themes with a Gaussian mixture on their standardised profile, then bootstrap.

    The bootstrap resamples participants with replacement, recomputes the profiles and refits the
    mixture. `stability` = how often a theme stays with the themes of its own group (1 = always).
    The bootstrap also gives 95% intervals for spontaneity and coverage.
    """
    features = features or PROFILE_FEATURES
    ok = profiles.dropna(subset=features).reset_index(drop=True)
    X = StandardScaler().fit_transform(ok[features])
    if k is None:
        k, bic = choose_k(X, seed=seed)
    else:
        bic = {}
    gmm = _fit_gmm(X, k, seed)
    labels = gmm.predict(X)
    ok["profile_prob"] = gmm.predict_proba(X).max(axis=1)

    centres = ok.groupby(labels)[features].mean()
    cuts = tuple(ok["spontaneity"].quantile([1 / 3, 2 / 3]))
    names = {g: _profile_name(centres.loc[g], cuts) for g in centres.index}
    if len(centres) == 1:
        names = {g: "single profile" for g in centres.index}
    # two groups in the same quadrant: tell them apart by their spontaneity, then by coverage
    for name in set(names.values()):
        same = [g for g in names if names[g] == name]
        if len(same) > 1:
            same.sort(key=lambda g: -centres.loc[g, "spontaneity"])
            for rank, g in enumerate(same):
                names[g] = (
                    f"{name} ({'more' if rank == 0 else 'less'} spontaneous)"
                    if len(same) == 2
                    else f"{name} ({rank + 1} of {len(same)} by spontaneity)"
                )
    ok["profile"] = [names[g] for g in labels]

    rng = np.random.default_rng(seed)
    people = answers["participant"].unique()
    same = np.zeros((len(ok), len(ok)))
    seen = np.zeros((len(ok), len(ok)))
    boot = {f: [] for f in ("spontaneity", "coverage")}
    for b in range(n_boot):
        pick = rng.choice(people, size=len(people), replace=True)
        a_b, m_b, s_b = _resample(answers, mentions, solicited, pick)
        p_b = theme_profiles(a_b, m_b, s_b, themes).set_index("theme_id")
        p_b = p_b.reindex(ok["theme_id"])
        for f, values in boot.items():
            values.append(p_b[f].to_numpy(float))
        keep = p_b[features].notna().all(axis=1).to_numpy()
        if keep.sum() <= k:
            continue
        Xb = StandardScaler().fit_transform(p_b.loc[keep, features])
        lab = np.full(len(ok), -1)
        lab[keep] = _fit_gmm(Xb, k, seed + b + 1).predict(Xb)
        both = np.outer(keep, keep)
        seen += both
        same += both & (lab[:, None] == lab[None, :])
    co = np.divide(same, seen, out=np.full_like(same, np.nan), where=seen > 0)
    group_mates = labels[:, None] == labels[None, :]
    np.fill_diagonal(group_mates, False)
    ok["stability"] = [
        np.nanmean(co[i, group_mates[i]]) if group_mates[i].any() else np.nan
        for i in range(len(ok))
    ]
    for f, values in boot.items():
        arr = np.array(values)
        ok[f"{f}_lo"] = np.nanpercentile(arr, 2.5, axis=0)
        ok[f"{f}_hi"] = np.nanpercentile(arr, 97.5, axis=0)
    info = {"k": k, "bic": bic, "features": features, "co_assignment": co}
    return ok, info


def _resample(
    answers: pd.DataFrame, mentions: pd.DataFrame, solicited: pd.DataFrame, people: np.ndarray
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Bootstrap copy of the corpus: drawn participants get new ids, so duplicates count twice."""
    parts_a, parts_m, parts_s = [], [], []
    by_person = {p: g for p, g in answers.groupby("participant")}
    for i, p in enumerate(people):
        g = by_person[p]
        suffix = f"~{i}"
        ids = set(g["answer_id"])
        parts_a.append(
            g.assign(
                answer_id=g["answer_id"].astype(str) + suffix,
                interview_id=g["interview_id"].astype(str) + suffix,
                participant=f"{p}{suffix}",
            )
        )
        for src, dst in ((mentions, parts_m), (solicited, parts_s)):
            sub = src[src["answer_id"].isin(ids)]
            dst.append(sub.assign(answer_id=sub["answer_id"].astype(str) + suffix))
    return pd.concat(parts_a), pd.concat(parts_m), pd.concat(parts_s)


# --------------------------------------------------------------------------- command line


def run(
    answers: pd.DataFrame,
    mentions: pd.DataFrame,
    themes: pd.DataFrame,
    judge: Callable[..., list[list[Any]]],
    n_boot: int = 200,
    k: int | None = None,
    seed: int = 42,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Whole pipeline: judge -> profiles -> Gaussian mixture + bootstrap."""
    check_inputs(answers, mentions, themes)
    solicited = solicitations(answers, themes, judge)
    profiles = theme_profiles(answers, mentions, solicited, themes)
    grouped, info = profile_themes(
        profiles, answers, mentions, solicited, themes, k=k, n_boot=n_boot, seed=seed
    )
    info["solicited"] = solicited
    out = profiles.merge(
        grouped[
            ["theme_id", "profile", "profile_prob", "stability"]
            + [c for c in grouped.columns if c.endswith(("_lo", "_hi"))]
        ],
        on="theme_id",
        how="left",
    )
    return out, info


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--answers", required=True)
    p.add_argument("--mentions", required=True)
    p.add_argument("--themes", required=True)
    p.add_argument("--judge", choices=["ollama", "lexical"], default="ollama")
    p.add_argument("--model", default="qwen2.5:7b")
    p.add_argument("--strict", action="store_true", help="strict judge prompt")
    p.add_argument("--host", default=None)
    p.add_argument("--cache", default="solicitation_cache.jsonl")
    p.add_argument("--k", type=int, default=None, help="number of profiles (default: BIC)")
    p.add_argument("--n-boot", type=int, default=200)
    p.add_argument("--out", default="theme_profiles.csv")
    args = p.parse_args()

    answers = pd.read_csv(args.answers)
    mentions = pd.read_csv(args.mentions)
    themes = pd.read_csv(args.themes)
    if args.judge == "ollama":
        from interview_analysis.llm_coding.client import OllamaChat

        judge: Callable[..., Any] = OllamaJudge(
            OllamaChat(args.model, args.host, think=False),
            args.model,
            cache=args.cache,
            system=STRICT_JUDGE_SYSTEM if args.strict else JUDGE_SYSTEM,
        )
    else:
        judge = LexicalJudge()
    out, info = run(answers, mentions, themes, judge, n_boot=args.n_boot, k=args.k)
    out.to_csv(args.out, index=False)
    print(f"{len(out)} themes, {info['k']} profiles -> {args.out}")
    print(out.groupby("profile")["theme_id"].count().to_string())


if __name__ == "__main__":
    main()
