"""Add WhisperX word score + pyannote speaker id to the VTC-aligned word table.

<out>/whisperx_aligned/<subj>/<vid>_aligned.csv + <out>/whisperx_outputs_diarised/<subj>/<vid>_diarised.json
-> <out>/whisperx_merged/<subj>/<vid>_merged.csv. Words are matched on (start, end) to 3 dp, else nearest within 10 ms.
"""
import argparse
import json

import pandas as pd
from tqdm import tqdm

from bvtx.common import layout, subjects


def merge_one(csv_path, json_path, out_path):
    df = pd.read_csv(csv_path)
    words = [dict(start=w.get("start"), end=w.get("end"), score=w.get("score"), speaker=w.get("speaker", ""))
             for seg in json.load(open(json_path)).get("segments", []) for w in seg.get("words", [])]
    words = [w for w in words if w["start"] is not None and w["end"] is not None]
    lookup = {(round(w["start"], 3), round(w["end"], 3)): w for w in words}
    scores, speakers = [], []
    for start, end in zip(df.token_start_time, df.token_end_time):
        m = None
        if not (pd.isna(start) or pd.isna(end)):
            m = lookup.get((round(start, 3), round(end, 3)))
            if m is None:
                best = min(words, key=lambda w: abs(w["start"] - start) + abs(w["end"] - end), default=None)
                if best and abs(best["start"] - start) + abs(best["end"] - end) < 0.01:
                    m = best
        scores.append(m["score"] if m else None)
        speakers.append(m["speaker"] if m else None)
    df["score"], df["speaker_id"] = scores, speakers
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True)
    p.add_argument("--subject", default="")
    a = p.parse_args(argv)
    L = layout(a.out)
    total = ok = 0
    for sid in subjects(L.aligned, a.subject):
        if not (L.diarised / sid).is_dir():
            print(f"{sid}: no diarised files")
            continue
        for c in tqdm(sorted((L.aligned / sid).glob("*_aligned.csv")), desc=sid):
            total += 1
            base = c.name.removesuffix("_aligned.csv")
            j = L.diarised / sid / f"{base}_diarised.json"
            if not j.exists():
                print(f"warning: no diarised json for {c.name}")
                continue
            try:
                merge_one(c, j, L.merged / sid / f"{base}_merged.csv")
                ok += 1
            except Exception as e:
                print(f"error merging {c} with {j}: {e}")
    print(f"merged {ok} of {total} files")


if __name__ == "__main__":
    main()
