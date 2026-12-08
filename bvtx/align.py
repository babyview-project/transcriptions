"""Label each WhisperX word with the VTC voice type that overlaps it most.

<out>/whisperx_outputs/<subj>/<vid>.json + <out>/vtc_outputs/<subj>/rttm.csv -> <out>/whisperx_aligned/<subj>/<vid>_aligned.csv.
Words with no overlapping VTC segment get speaker "unknown".
"""
import argparse
import json

import pandas as pd
from tqdm import tqdm

from bvtx.common import layout, subjects


def load_vtc(path) -> pd.DataFrame | None:
    if not path.exists():
        print(f"no rttm.csv at {path}")
        return None
    d = pd.read_csv(path)
    if d.empty:
        return None
    d = d[["uid", "start_time_s", "duration_s", "label"]].copy()
    d["end_time_s"] = d.start_time_s + d.duration_s
    return d


def align_words(data: dict, vtc: pd.DataFrame, uid: str) -> list[dict]:
    rows, token_id = [], 0
    for seg_idx, seg in enumerate(data.get("segments", [])):
        for word_num, w in enumerate(seg.get("words") or []):
            start, end = w.get("start"), w.get("end")
            if start is None or end is None:
                continue
            ov = vtc[(vtc.start_time_s < end) & (vtc.end_time_s > start)]
            if ov.empty:
                label = "unknown"
            else:
                # VTC segment with the longest overlap with the word; ties go to the earliest segment.
                # (Up to 2026.1 this used a miscomputed overlap that was always 0, so ties fell to sort order.)
                overlap = ov.end_time_s.clip(upper=end) - ov.start_time_s.clip(lower=start)
                label = ov.label.iloc[overlap.to_numpy().argmax()]
            rows.append(dict(video_id=uid, token_id=token_id, utterance_id=seg_idx, utterance=seg.get("text", ""),
                             token_num=word_num, token=w.get("word", ""), token_start_time=start,
                             token_end_time=end, speaker=label))
            token_id += 1
    return rows


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True)
    p.add_argument("--subject", default="")
    a = p.parse_args(argv)
    L = layout(a.out)
    for sid in subjects(L.transcripts, a.subject):
        vtc = load_vtc(L.vtc / sid / "rttm.csv")
        if vtc is None:
            continue
        for j in tqdm(sorted((L.transcripts / sid).glob("*.json")), desc=sid):
            cur = vtc[vtc.uid == j.stem].sort_values("start_time_s", kind="stable")
            out = L.aligned / sid / f"{j.stem}_aligned.csv"
            if cur.empty:
                print(f"  no VTC rows for {j.stem}; skip align")
                continue
            if out.exists():
                continue
            rows = align_words(json.load(open(j)), cur, j.stem)
            if rows:
                out.parent.mkdir(parents=True, exist_ok=True)
                pd.DataFrame(rows).to_csv(out, index=False)


if __name__ == "__main__":
    main()
