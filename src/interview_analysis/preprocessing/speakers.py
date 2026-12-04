"""Load diarized transcripts and assign speaker roles from content.

Diarization labels are not reliable (SPEAKER_00 is not always the experimenter), so the experimenter
is identified
as the speaker with the highest share of questions and interviewing cues, and the participant as the
remaining
speaker with the most words. Spurious extra speakers are ignored.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

EXPERIMENTER_CUES = re.compile(
    r"\b(can you (?:describe|tell|elaborate|explain)|do you (?:think|feel|have|remember)|did you|"
    r"how did you|what do you|"
    r"you mean|feel free|the question|for example|so basically|i see|interesting|any (?:comments|"
    r"other)|"
    r"subject number|first condition|second condition|let'?s start|was it|is it)\b",
    re.IGNORECASE,
)


def clean_segments(raw: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep segments with text and valid start/end times."""
    out = []
    for seg in raw:
        text = (seg.get("text") or "").strip()
        try:
            start, end = float(seg["start"]), float(seg["end"])
        except (KeyError, TypeError, ValueError):
            continue
        if text and end >= start:
            out.append({"start": start, "end": end, "text": text})
    return out


def experimenter_score(segments: list[dict[str, Any]]) -> float:
    """Higher for speakers who ask many questions and use interviewing cues."""
    if not segments:
        return -9.0
    texts = [s["text"] for s in segments]
    question_share = np.mean(["?" in t for t in texts])
    cue_density = np.mean(
        [len(EXPERIMENTER_CUES.findall(t)) / max(len(t.split()) / 50, 1) for t in texts]
    )
    return float(4 * question_share + 2 * cue_density)


def assign_roles(candidates: list[dict[str, Any]], min_gap: float = 0.5) -> dict[str, Any] | None:
    """Pick experimenter and participant among the speakers of one interview."""
    candidates = [c for c in candidates if c["segments"]]
    if len(candidates) < 2:
        return None
    for c in candidates:
        c["score"] = experimenter_score(c["segments"])
        c["n_words"] = sum(len(s["text"].split()) for s in c["segments"])
    exp = max(candidates, key=lambda c: c["score"])
    part = max((c for c in candidates if c is not exp), key=lambda c: c["n_words"])
    return {
        "experimenter": exp,
        "participant": part,
        "ambiguous": exp["score"] - part["score"] < min_gap,
    }


def load_interviews(
    study: dict[str, Any], root: Path | str
) -> tuple[list[dict[str, Any]], pd.DataFrame]:
    """Load all interviews of a study described by its config.

    Returns a list of interviews (dicts with participant, session, condition, interview_id,
    exp_segs, part_segs)
    and a diagnostics table of the role assignment.
    """
    cfg = study["transcripts"]
    pattern = re.compile(cfg["filename_pattern"], re.IGNORECASE)
    skip = cfg.get("skip_if_name_contains", [])
    conditions = {k.lower(): v for k, v in (study.get("conditions") or {}).items()}
    grouped: dict[tuple, list[dict[str, Any]]] = {}

    for path in sorted(Path(root).rglob(cfg.get("glob", "*.json"))):
        if any(s in path.name.lower() for s in skip):
            continue
        m = pattern.match(path.name)
        if not m:
            continue
        g = m.groupdict()
        participant = (
            path.parent.name.upper()
            if cfg.get("participant_from_folder")
            else g["participant"].upper()
        )
        session = int(g.get("session") or 1)
        condition = None
        if "condition" in g and g["condition"] is not None:
            condition = conditions.get(g["condition"].lower())
            if condition is None:
                continue  # unknown or duplicate label (e.g. "Sync_2")
        segments = clean_segments(json.loads(path.read_text(encoding="utf-8")).get("segments", []))
        grouped.setdefault((participant, session, condition), []).append(
            {"speaker": g["speaker"].upper(), "segments": segments}
        )

    interviews, diagnostics = [], []
    for (participant, session, condition), candidates in sorted(
        grouped.items(), key=lambda kv: (kv[0][0], kv[0][1])
    ):
        meta = {
            "participant": participant,
            "session": session,
            "condition": condition,
            "interview_id": f"{participant}-{session}" + (f"-{condition}" if condition else ""),
        }
        roles = assign_roles(candidates)
        if roles is None:
            diagnostics.append({**meta, "status": "single speaker (excluded)"})
            continue
        diagnostics.append(
            {
                **meta,
                "experimenter_label": roles["experimenter"]["speaker"],
                "participant_label": roles["participant"]["speaker"],
                "experimenter_score": round(roles["experimenter"]["score"], 2),
                "participant_score": round(roles["participant"]["score"], 2),
                "status": "ambiguous" if roles["ambiguous"] else "ok",
            }
        )
        interviews.append(
            {
                **meta,
                "exp_segs": roles["experimenter"]["segments"],
                "part_segs": roles["participant"]["segments"],
            }
        )
    return interviews, pd.DataFrame(diagnostics)
