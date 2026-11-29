"""Rebuild speaker turns from the per-speaker transcription files.

The transcription pipeline writes one json per speaker, cut into short segments, and each
segment gets a `previous_other` = the last *segment* the other speaker said. So when someone
talks for 5 segments in a row, all 5 carry the same `previous_other`, and it's often just the
end of the question ("How did you find it?") instead of the whole question.

Here we put all the speakers of a recording back on one timeline, merge consecutive segments
of the same speaker into one turn, and give each turn the full previous turn of the other
speaker as context.
"""

import json
from pathlib import Path

import pandas as pd

SEGMENT_COLUMNS = ["recording", "speaker", "start", "end", "text", "previous_other"]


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
    `previous_turn`, which replaces the old `previous_other`.
    """
    seg = segments[~segments["speaker"].isin(skip_speakers)]
    seg = seg[seg["text"] != ""]
    seg = seg.sort_values(["recording", "start", "end"], kind="stable")

    # a new turn starts when the speaker changes or when we enter a new recording
    new_turn = (seg["speaker"] != seg["speaker"].shift()) | (
        seg["recording"] != seg["recording"].shift()
    )
    seg = seg.assign(turn_id=new_turn.cumsum())

    turns = (
        seg.groupby("turn_id", sort=True)
        .agg(
            recording=("recording", "first"),
            speaker=("speaker", "first"),
            start=("start", "min"),
            end=("end", "max"),
            text=("text", " ".join),
            n_segments=("text", "size"),
        )
        .reset_index(drop=True)
    )

    # turn number inside each recording, starting at 0
    turns.insert(1, "turn", turns.groupby("recording").cumcount())

    same_rec = turns["recording"] == turns["recording"].shift()
    turns["previous_speaker"] = turns["speaker"].shift().where(same_rec)
    turns["previous_turn"] = turns["text"].shift().where(same_rec).fillna("")
    turns["previous_speaker"] = turns["previous_speaker"].fillna("")
    return turns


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
