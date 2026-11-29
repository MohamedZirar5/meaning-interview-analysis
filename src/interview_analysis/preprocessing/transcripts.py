"""Load diarized transcripts and rebuild each interview as a sequence of turns.

The raw layout (see configs/studies/<study>.yaml, `files`) is one JSON file per
speaker per recording. Condition and order are parsed from the file name. For each
recording we merge the speakers' segments by start time, find which speaker is the
participant, and collapse consecutive segments of the same role into turns.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from interview_analysis.config import study_data_dir

PARTICIPANT = "participant"
INTERVIEWER = "interviewer"
UNKNOWN = "unknown"


@dataclass
class Segment:
    start: float
    end: float
    speaker: str
    text: str


@dataclass
class Turn:
    role: str
    text: str
    start: float
    end: float
    part: int = 1


@dataclass
class Recording:
    recording_id: str
    participant: str
    order: int
    condition: str
    part: int
    segments: list[Segment] = field(default_factory=list)


@dataclass
class Interview:
    interview_id: str
    participant: str
    order: int
    condition: str
    turns: list[Turn]
    # per recording part: which diarization label is the participant, and how we decided
    roles: dict[int, dict[str, str]]


# ---------------------------------------------------------------- file names


def parse_filename(name: str, pattern: str) -> dict[str, str] | None:
    if name.startswith("._"):  # macOS metadata files
        return None
    m = re.match(pattern.strip(), name)
    return m.groupdict() if m else None


def _normalize_condition(raw: str, conditions: list[str]) -> str:
    for c in conditions:
        if raw.lower() == c.lower():
            return c
    raise ValueError(f"condition '{raw}' is not in the study conditions {conditions}")


# ---------------------------------------------------------------- loading


def load_recordings(study: dict[str, Any], data_dir: Path | None = None) -> list[Recording]:
    files_cfg = study["files"]
    fields = files_cfg.get("segment_fields", {})
    f_start, f_end, f_text = (fields.get(k, k) for k in ("start", "end", "text"))
    data_dir = Path(data_dir) if data_dir else study_data_dir(study)
    if not data_dir.exists():
        raise FileNotFoundError(f"no data at {data_dir} (see data_dir in the study config)")

    recordings: dict[str, Recording] = {}
    for path in sorted(data_dir.glob(files_cfg["glob"])):
        meta = parse_filename(path.name, files_cfg["filename_pattern"])
        if meta is None:
            continue
        cond = _normalize_condition(meta["condition"], study["conditions"])
        part = int(meta.get("part") or 1)
        rec_id = f"{meta['participant']}-{meta['order']}-{cond}" + (f"_{part}" if part > 1 else "")
        rec = recordings.setdefault(
            rec_id,
            Recording(rec_id, meta["participant"], int(meta["order"]), cond, part),
        )
        with open(path, encoding="utf-8") as f:
            content = json.load(f)
        for seg in content.get(files_cfg.get("segments_key", "segments"), []):
            text = (seg.get(f_text) or "").strip()
            if text:
                rec.segments.append(
                    Segment(float(seg[f_start]), float(seg[f_end]), meta["speaker"], text)
                )
    for rec in recordings.values():
        rec.segments.sort(key=lambda s: s.start)
    return list(recordings.values())


# ---------------------------------------------------------------- roles


def detect_participant(rec: Recording, study: dict[str, Any]) -> tuple[str, str]:
    """Return (participant speaker label, method).

    Heuristic, to be replaced by Christophe's role correction when it lands in src/:
    the interviewer is the speaker with the highest share of segments containing a '?',
    the participant is the speaker with the most words among the others.
    """
    spk_cfg = study.get("speakers", {})
    overrides = spk_cfg.get("participant_overrides") or {}
    if rec.recording_id in overrides:
        return overrides[rec.recording_id], "override"

    unknown = spk_cfg.get("unknown_label", "UNKNOWN")
    stats: dict[str, dict[str, float]] = {}
    for s in rec.segments:
        if s.speaker == unknown:
            continue
        st = stats.setdefault(s.speaker, {"words": 0, "segments": 0, "questions": 0})
        st["words"] += len(s.text.split())
        st["segments"] += 1
        st["questions"] += "?" in s.text
    if not stats:
        raise ValueError(f"{rec.recording_id}: no labelled speaker")
    if len(stats) == 1:
        return next(iter(stats)), "single_speaker"

    q_ratio = {spk: st["questions"] / st["segments"] for spk, st in stats.items()}
    interviewer = max(q_ratio, key=q_ratio.get)
    others = {spk: st for spk, st in stats.items() if spk != interviewer}
    participant = max(others, key=lambda spk: others[spk]["words"])
    return participant, "auto"


# ---------------------------------------------------------------- turns


_WORD = re.compile(r"[a-z]+(?:[-'][a-z]+)*")


def is_filler(text: str, fillers: list[str]) -> bool:
    """True if the text only contains filler words ("Yeah. Okay." / "Mm-hmm")."""
    fill = {str(f).lower() for f in fillers}
    return all(w in fill for w in _WORD.findall(text.lower()))


def recording_to_turns(rec: Recording, participant_label: str, study: dict[str, Any]) -> list[Turn]:
    spk_cfg = study.get("speakers", {})
    unknown = spk_cfg.get("unknown_label", "UNKNOWN")
    drop_unknown = spk_cfg.get("drop_unknown", True)
    fillers = study.get("fillers", [])

    turns: list[Turn] = []
    for s in rec.segments:
        if s.speaker == unknown:
            if drop_unknown:
                continue
            role = UNKNOWN
        else:
            role = PARTICIPANT if s.speaker == participant_label else INTERVIEWER
        # interviewer backchannels ("mm-hmm") must not cut an answer in two
        if role == INTERVIEWER and is_filler(s.text, fillers):
            continue
        if turns and turns[-1].role == role:
            turns[-1].text += " " + s.text
            turns[-1].end = s.end
        else:
            turns.append(Turn(role, s.text, s.start, s.end, rec.part))
    return turns


def load_interviews(study: dict[str, Any], data_dir: Path | None = None) -> list[Interview]:
    """All interviews of a study, with turns in order (split recordings are concatenated)."""
    by_interview: dict[str, list[Recording]] = {}
    for rec in load_recordings(study, data_dir):
        key = f"{rec.participant}-{rec.order}-{rec.condition}"
        by_interview.setdefault(key, []).append(rec)

    interviews = []
    for key in sorted(by_interview):
        recs = sorted(by_interview[key], key=lambda r: r.part)
        turns: list[Turn] = []
        roles = {}
        for rec in recs:
            label, method = detect_participant(rec, study)
            roles[rec.part] = {"participant_label": label, "method": method}
            turns.extend(recording_to_turns(rec, label, study))
        r0 = recs[0]
        interviews.append(Interview(key, r0.participant, r0.order, r0.condition, turns, roles))
    return interviews
