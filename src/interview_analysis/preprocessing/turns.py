"""Rebuild speaker turns from the per-speaker transcription files.

The transcription pipeline writes one json per speaker, cut into short segments, and each
segment gets a `previous_other` = the last *segment* the other speaker said. So when someone
talks for 5 segments in a row, all 5 carry the same `previous_other`, and it's often just the
end of the question ("How did you find it?") instead of the whole question.

Here we put all the speakers of a recording back on one timeline, merge consecutive segments
of the same speaker into one turn, and give each turn the full previous turn of the other
speaker as context.

The other steps are optional, depending on what you need:

    turns = build_turns(load_segments(data_dir), skip_speakers=[unknown_label])
    turns = add_metadata(turns, config) # participant, order, condition, interview
    turns = add_roles(turns, config) # who is the participant, who is the interviewer
    turns = clean_turns(turns, config["fillers"]) # interviewer "mm-hmm" no longer cuts answers
"""

import json
import re
from pathlib import Path

import pandas as pd

SEGMENT_COLUMNS = ["recording", "speaker", "start", "end", "text", "previous_other"]
PARTICIPANT = "participant"
INTERVIEWER = "interviewer"

_WORD = re.compile(r"[a-z]+(?:[-'][a-z]+)*")


def load_segments(data_dir):
    """Read every *.transcription.json under data_dir into one segment table."""
    rows = []
    for path in sorted(Path(data_dir).rglob("*.transcription.json")):
        if path.name.startswith("."):  # hidden / OS metadata files
            continue
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        for seg in d["segments"]:
            rows.append(
                {
                    "recording": d["filename"],
                    "speaker": d["speaker"],
                    "start": seg["start"],
                    "end": seg["end"],
                    "text": seg["text"].strip(),
                    "previous_other": seg.get("previous_other", ""),
                }
            )
    return pd.DataFrame(rows, columns=SEGMENT_COLUMNS)


def build_turns(segments, skip_speakers=()):
    """Merge consecutive segments of the same speaker into turns.

    Segments from skip_speakers (usually speakers.unknown_label from the study config) are
    dropped before merging, so a one word "unknown speaker" segment doesn't cut an answer in two.

    Returns one row per turn with the full text of the previous turn (other speaker) in
    `previous_turn`, which replaces the old `previous_other`. `n_question_segments` counts the
    segments with a "?", add_roles uses it.
    """
    seg = segments[~segments["speaker"].isin(skip_speakers)]
    seg = seg[seg["text"] != ""]
    seg = seg.sort_values(["recording", "start", "end"], kind="stable")
    seg = seg[["recording", "speaker", "start", "end", "text"]].assign(
        n_segments=1,
        n_question_segments=seg["text"].str.contains("?", regex=False).astype(int),
    )
    return _merge_turns(seg)


def _merge_turns(rows):
    """Merge consecutive rows of the same speaker into one turn, number the turns inside each
    recording and add the previous turn as context. Used on segments and again by clean_turns."""
    rows = rows.drop(columns=["turn", "previous_speaker", "previous_turn"], errors="ignore")

    # a new turn starts when the speaker changes or when we enter a new recording
    new_turn = (rows["speaker"] != rows["speaker"].shift()) | (
        rows["recording"] != rows["recording"].shift()
    )
    how = {"start": "min", "end": "max", "text": " ".join,
           "n_segments": "sum", "n_question_segments": "sum"}
    # the other columns (participant, condition, role...) are the same inside a turn
    agg = {col: how.get(col, "first") for col in rows.columns}
    turns = rows.groupby(new_turn.cumsum(), sort=True).agg(agg).reset_index(drop=True)

    # turn number inside each recording, starting at 0
    turns.insert(1, "turn", turns.groupby("recording").cumcount())

    same_rec = turns["recording"] == turns["recording"].shift()
    turns["previous_speaker"] = turns["speaker"].shift().where(same_rec).fillna("")
    turns["previous_turn"] = turns["text"].shift().where(same_rec).fillna("")
    return turns


def is_filler(text, fillers):
    """True if the text only has filler words ("Yeah. Okay.", "Mm-hmm.")."""
    fillers = {str(f).lower() for f in fillers}
    return all(word in fillers for word in _WORD.findall(text.lower()))


def add_metadata(turns, study):
    """Add participant, order, condition and interview, read from the recording name.

    Uses filename_pattern (a regex with named groups) and condition_labels from the study
    config. The interview is the part of the name the pattern matches, so the two halves of a
    split recording (VM19-2-Sync.WAV and VM19-2-Sync_2.WAV) end up in the same interview.
    """
    pattern = study.get("filename_pattern")
    if not pattern:
        raise ValueError("add_metadata needs filename_pattern in the study config")

    rows, bad = {}, []
    for name in turns["recording"].unique():
        match = re.search(pattern, name)
        if match is None:
            bad.append(name)
        else:
            rows[name] = {**match.groupdict(), "interview": match.group(0)}
    if bad:
        raise ValueError(f"recordings that don't match filename_pattern: {bad}")

    meta = pd.DataFrame.from_dict(rows, orient="index")
    if "order" in meta:
        meta["order"] = meta["order"].astype(int)
    if "condition" in meta:
        labels = study.get("condition_labels") or {}
        meta["condition"] = meta["condition"].map(lambda c: labels.get(c, c))
        unknown = set(meta["condition"]) - set(study["conditions"])
        if unknown:
            raise ValueError(f"conditions {unknown} are not in the study conditions "
                             "(add them to condition_labels)")
    return turns.join(meta, on="recording")


def add_roles(turns, study):
    """Add a `role` column: participant, interviewer, or empty when we can't tell.

    SPEAKER_00 is not always the interviewer, so it's decided per recording. The interviewer is
    the speaker whose segments are most often questions (a share, not a count, so a participant
    who talks a lot and asks a few questions back doesn't win), and the participant is the one
    who talks the most among the others. A recording with a single speaker (diarization didn't
    split the two people) and any extra speaker get no role.

    speakers.participant_overrides in the study config fixes a recording by hand:
    {recording name: speaker label of the participant}.
    """
    speakers = study.get("speakers") or {}
    overrides = speakers.get("participant_overrides") or {}
    known = turns[turns["speaker"] != speakers.get("unknown_label")]
    stats = (
        known.assign(words=known["text"].str.split().str.len())
        .groupby(["recording", "speaker"])[["n_segments", "n_question_segments", "words"]]
        .sum()
    )

    roles = {}
    for recording, s in stats.groupby(level="recording"):
        s = s.droplevel("recording")
        if len(s) < 2:
            continue # a single speaker, we can't tell who it is
        question_share = s["n_question_segments"] / s["n_segments"]
        if recording in overrides:
            participant = overrides[recording]
            if participant not in s.index:
                raise ValueError(
                    f"participant_overrides: {recording} has no speaker {participant}"
                )
            interviewer = question_share.drop(participant).idxmax()
        else:
            interviewer = question_share.idxmax()
            participant = s["words"].drop(interviewer).idxmax()
        roles[(recording, participant)] = PARTICIPANT
        roles[(recording, interviewer)] = INTERVIEWER

    role = [roles.get(key) for key in zip(turns["recording"], turns["speaker"])]
    return turns.assign(role=role)


def clean_turns(turns, fillers=()):
    """Keep only the participant and interviewer turns, and stop the interviewer's "mm-hmm" from
    cutting an answer in two.

    Needs the `role` column from add_roles. Turns without a role are dropped, and so are the
    interviewer turns made only of fillers that sit between two participant turns. What is left
    is merged and numbered again. A participant "yeah" between two interviewer turns is kept,
    it's often the answer to a yes/no question.
    """
    turns = turns[turns["role"].notna()].sort_values(["recording", "turn"])
    same_rec = (turns["recording"] == turns["recording"].shift()) & (
        turns["recording"] == turns["recording"].shift(-1)
    )
    inside_answer = (turns["role"].shift() == PARTICIPANT) & (
        turns["role"].shift(-1) == PARTICIPANT
    )
    backchannel = (
        (turns["role"] == INTERVIEWER)
        & same_rec
        & inside_answer
        & turns["text"].map(lambda text: is_filler(text, fillers))
    )
    return _merge_turns(turns[~backchannel])


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Merge transcription segments into turns.")
    parser.add_argument("data_dir", help="folder with the *.transcription.json files")
    parser.add_argument("--study", help="study config name, e.g. sync_async (to skip unknown_label)")
    parser.add_argument("--out", help="output .csv or .pkl, default data/interim/<study>/turns.csv")
    args = parser.parse_args()

    repo = Path(__file__).parents[3]
    out = Path(args.out or repo / "data" / "interim" / (args.study or "default") / "turns.csv")
    out.parent.mkdir(parents=True, exist_ok=True)

    skip = []
    if args.study:
        import yaml

        config_path = repo / "configs" / "studies" / f"{args.study}.yaml"
        with open(config_path, encoding="utf-8") as f:
            unknown = yaml.safe_load(f).get("speakers", {}).get("unknown_label")
        if unknown:
            skip = [unknown]

    segments = load_segments(args.data_dir)
    turns = build_turns(segments, skip_speakers=skip)
    if out.suffix == ".pkl":
        turns.to_pickle(out)
    else:
        turns.to_csv(out, index=False)
    print(f"{len(segments)} segments -> {len(turns)} turns, {turns['recording'].nunique()} recordings")
    print(f"saved to {out}")
